"""Distill general decoupled vertical+roll leg impedance into an RMA Student actor while retaining terrain, yaw, and parking."""

import argparse
from contextlib import ExitStack
from itertools import cycle, islice, product
import json
from math import cos, pi
from pathlib import Path
from time import monotonic

import genesis as gs
import torch
from genesis.utils.geom import transform_by_quat
from torch.nn import functional as F

from configs.schema import SNAPSHOT_NAME, TRAINING_DIR
from eval.complex_terrain import AcceptanceEnv, COURSE_END_X, SURFACES
from eval.harness import configure_eval_locomotion, load_eval_batch, load_eval_policies
from rl.evaluator import attach_local_view
from rl.symmetry import mirror_actions, mirror_locomotion_data
from viz.live_view import TrainingView


DISTURB_HEIGHTS = (0.18, 0.20, 0.24, 0.28, 0.30)
DISTURB_MOTIONS = (
    (0.0, 0.0), (0.0, 0.0),
    (0.6, 0.0), (-0.6, 0.0), (1.2, 0.0),
    (0.0, 0.8), (0.0, -0.8), (0.0, 2.0), (0.0, -2.0),
    (0.6, 0.8), (0.6, -0.8),
)
YAW_RATES = (-2.8, -2.0, -1.2, 1.2, 2.0, 2.8)
REPLAY_CAP_PER_STEP = 1024


class DisturbImitationEnv(AcceptanceEnv):
    """AcceptanceEnv extended with per-env external wrench injection for flat disturbance & parking push pools."""

    disturb_ids = None
    disturb_force_world = None
    disturb_torque_body = None
    push_ids = None
    push_wrench = None

    def _apply_external_wrench(self):
        if self.disturb_ids is not None and self.disturb_ids.numel():
            ids = self.disturb_ids
            torque_world = transform_by_quat(
                self.disturb_torque_body[ids], self.robot.get_quat(envs_idx=ids).contiguous()
            )
            self.disturb_link.apply_external_wrench(
                self.disturb_force_world[ids, None], torque_world[:, None], envs_idx=ids
            )
        if self.push_ids is not None and self.push_ids.numel():
            ids = self.push_ids
            self.robot.control_dofs_force(self.push_wrench[ids], self.base_dofs, envs_idx=ids)


def expand_cases(cases, count):
    if count >= len(cases):
        return list(islice(cycle(cases), count))
    return [cases[i * len(cases) // count] for i in range(count)]


def build_pools(num_envs):
    n_disturb = round(num_envs * 0.375)
    n_terrain = round(num_envs * 0.375)
    n_yaw = (num_envs - n_disturb - n_terrain) // 2
    n_park = num_envs - n_disturb - n_terrain - n_yaw

    disturb_base = [
        ("flat", False, 0.0, h) for h in DISTURB_HEIGHTS
    ]
    disturb_cases = expand_cases(disturb_base, n_disturb)

    terrain_base = []
    for surface in SURFACES:
        rep = 4 if surface in ("bars", "stairs", "inv_stairs_high") else (3 if surface in ("rough", "rough_slope") else 2)
        terrain_base += list(product((surface,), (False, True), (0.65, 0.80), (0.18, 0.24))) * rep
    terrain_cases = expand_cases(terrain_base, n_terrain)

    yaw_base = list(product(("flat",), (False,), (0.0,), (0.18, 0.20, 0.24)))
    yaw_cases = expand_cases(yaw_base, n_yaw)

    park_base = [("flat", False, 0.0, 0.20), ("flat", False, 0.35, 0.20), ("flat", True, 0.35, 0.20)]
    park_cases = expand_cases(park_base, n_park)

    return disturb_cases, terrain_cases, yaw_cases, park_cases


def sample_indices(mask, cap=REPLAY_CAP_PER_STEP):
    ids = mask.nonzero(as_tuple=True)[0]
    if ids.numel() <= cap:
        return ids
    perm = torch.randperm(ids.numel(), device=ids.device)[:cap]
    return ids[perm]


def decoupled_impedance_delta(obs_policy, height_cmd, prev_hmean, dt, kp_z, kd_z, kp_r, kd_r):
    """General observable-only decoupled vertical + roll impedance increment in leg action space."""
    h_obs = obs_policy[:, 26:28] / 5.0
    h_mean = h_obs.mean(dim=1)
    dh_mean = torch.zeros_like(h_mean) if prev_hmean is None else (h_mean - prev_hmean) / dt
    roll_rad = torch.atan2(-obs_policy[:, 8], -obs_policy[:, 9])
    roll_rate = obs_policy[:, 4]

    # Calibrated nominal equilibrium leg height across 0.17-0.33 m (<0.2 mm residual).
    h_ref = height_cmd + (0.0100 - 0.030 * (height_cmd - 0.20))
    err_z = h_ref - h_mean
    err_z_db = err_z.sign() * (err_z.abs() - 0.004).clamp_min(0.0)
    dh_db = dh_mean.sign() * (dh_mean.abs() - 0.05).clamp_min(0.0)
    ext_mean = (kp_z * err_z_db - kd_z * dh_db).clamp(-0.6, 1.1)

    roll_db = roll_rad.sign() * (roll_rad.abs() - 0.012).clamp_min(0.0)
    rr_db = roll_rate.sign() * (roll_rate.abs() - 0.12).clamp_min(0.0)
    ext_diff = (kp_r * roll_db + kd_r * rr_db).clamp(-0.6, 0.6)

    ext_l = (ext_mean - ext_diff).clamp(-0.9, 1.2)
    ext_r = (ext_mean + ext_diff).clamp(-0.9, 1.2)
    return h_mean.clone(), ext_l, ext_r


@torch.inference_mode()
def collect_all(env, own_policy, teacher_policy, parking_policy, pools, args, view=None):
    disturb_cases, terrain_cases, yaw_cases, park_cases = pools
    n0, n1, n2, n3 = len(disturb_cases), len(terrain_cases), len(yaw_cases), len(park_cases)
    s0 = slice(0, n0)
    s1 = slice(n0, n0 + n1)
    s2 = slice(n0 + n1, n0 + n1 + n2)
    s3 = slice(n0 + n1 + n2, n0 + n1 + n2 + n3)
    cases = disturb_cases + terrain_cases + yaw_cases + park_cases
    total = len(cases)

    env.begin_courses(cases)
    # Randomize actuator/IMU delays within training bounds.
    env.auto_commands = True
    try:
        env._reset_delay_buffers(env.all_envs)
    finally:
        env.auto_commands = False

    # Set upper delays on half of yaw & parking retention envs for hardware-delay robustness.
    if env.leg_delay_steps is not None:
        half_yaw = torch.arange(s2.start, s2.stop, 2, device=env.device)
        env.leg_delay_steps[half_yaw, 0] = 10
        env.wheel_delay_steps[half_yaw, 0] = 10
        if env.leg_lpf_alpha is not None:
            env.leg_lpf_alpha[half_yaw, 0] = env.physics_dt / (env.physics_dt + 0.012)
        if env.imu_obs_delay_steps is not None:
            env.imu_obs_delay_steps[half_yaw] = 3

        half_park = torch.arange(s3.start, s3.stop, 2, device=env.device)
        env.leg_delay_steps[half_park, 0] = env._leg_delay_bounds[1]
        env.wheel_delay_steps[half_park, 0] = env._wheel_delay_bounds[1]
        if env.leg_lpf_alpha is not None:
            env.leg_lpf_alpha[half_park, 0] = env.physics_dt / (env.physics_dt + env._leg_lpf_tau_bounds[1])
        if env.imu_obs_delay_steps is not None:
            env.imu_obs_delay_steps[half_park] = env._imu_delay_bounds[1]

    # Configure Pool 0 (disturbance) motion commands & broadband wrench schedule.
    motions = env.commands.new_tensor(DISTURB_MOTIONS)
    m_idx = torch.arange(n0, device=env.device) % len(DISTURB_MOTIONS)
    env.goals[s0, :2] = motions[m_idx]
    env.disturb_link = env.robot.get_link("base_link")
    env.disturb_force_world = env.commands.new_zeros((total, 3))
    env.disturb_torque_body = torch.zeros_like(env.disturb_force_world)
    dt = env.control_dt
    dist_wait = torch.randint(round(1.0 / dt), round(2.2 / dt), (n0,), device=env.device)
    dist_pulse = torch.zeros(n0, dtype=torch.long, device=env.device)
    dist_recover = torch.zeros(n0, dtype=torch.long, device=env.device)
    # 75% execute impedance target (stiff state distribution), 25% execute base policy (deep-drop DAgger coverage).
    use_target_rollin = torch.rand(n0, device=env.device) < 0.75

    # Configure Pool 2 (precision yaw) targets.
    yaw_tbl = env.commands.new_tensor(YAW_RATES)
    yaw_target = yaw_tbl[torch.arange(n2, device=env.device) % len(YAW_RATES)]

    # Configure Pool 3 (parking anti-push) approach + push schedule.
    env.base_dofs = list(env.robot.get_joint("base_link").dofs_idx_local)
    env.push_wrench = env.commands.new_zeros((total, 6))
    park_push_sign = torch.where(torch.arange(n3, device=env.device) % 2 == 0, 12.0, -12.0)
    park_approach_end = round(2.0 / dt)
    park_push_start = round(5.5 / dt)
    park_push_end = round(5.62 / dt)

    direction = env.commands.new_tensor([-1.0 if rev else 1.0 for _, rev, _, _ in cases])
    active = torch.ones(total, dtype=torch.bool, device=env.device)
    crossed = torch.zeros(total, dtype=torch.bool, device=env.device)
    actor = own_policy.__self__

    outer = env.lanes.outer_bar_x
    bar_centers = env.commands.new_tensor((-outer, -outer / 3, outer / 3, outer))
    bar_surface = env.lanes.surfaces.index("bars")
    stair_surface = env.lanes.surfaces.index("stairs")
    rough_surface = env.lanes.surfaces.index("rough")
    inv_stair_surface = env.lanes.surfaces.index("inv_stairs_high")
    rough_slope_surface = env.lanes.surfaces.index("rough_slope")

    dist_x, dist_y, dist_w = [], [], []
    terr_ids, terr_x, terr_y, terr_w = [], [], [], []
    yp_x, yp_y, yp_w = [], [], []

    prev_hmean = None
    horizon = round(14.0 / dt)
    started = monotonic()

    for step in range(horizon):
        # Update Pool 0 disturbance timers & wrenches.
        dist_wait -= 1
        dist_pulse = (dist_pulse - 1).clamp_min(0)
        dist_recover = (dist_recover - 1).clamp_min(0)
        trigger = (dist_wait <= 0) & (dist_recover == 0) & active[s0]
        trig_ids = trigger.nonzero(as_tuple=True)[0]
        if trig_ids.numel():
            k = trig_ids.numel()
            f_mag = env.commands.new_empty(k).uniform_(60.0, 240.0)
            t_mag = env.commands.new_empty(k).uniform_(8.0, 36.0)
            mode = torch.randint(3, (k,), device=env.device)  # 0=pure_z, 1=pure_roll, 2=combined
            side = 2.0 * torch.randint(2, (k,), device=env.device) - 1.0
            env.disturb_force_world[trig_ids, 2] = -(f_mag * (mode != 1))
            env.disturb_torque_body[trig_ids, 0] = side * t_mag * (mode != 0)
            dur = torch.randint(round(0.06 / dt), round(0.45 / dt) + 1, (k,), device=env.device)
            dist_pulse[trig_ids] = dur
            dist_recover[trig_ids] = dur + round(0.55 / dt)
            dist_wait[trig_ids] = torch.randint(round(1.4 / dt), round(2.6 / dt), (k,), device=env.device)
        env.disturb_ids = ((dist_pulse > 0) & active[s0]).nonzero(as_tuple=True)[0]

        # Update Pool 2 yaw ramp.
        ramp = min(1.0, step * dt / 1.0)
        env.goals[s2, 1] = ramp * yaw_target

        # Update Pool 3 approach -> stop -> push.
        if step == park_approach_end:
            env.goals[s3, 0] = 0.0
        if park_push_start <= step < park_push_end:
            env.push_wrench[s3, 0] = park_push_sign
            env.push_ids = torch.arange(s3.start, s3.stop, device=env.device)[active[s3]]
        else:
            env.push_ids = None

        velocity, angular, _, _ = env._base_state()
        env._advance_commands(velocity, angular)
        obs = env.get_observations()

        base_action = own_policy(obs)
        # Pool 0 target = base_action + observable decoupled impedance (when grounded & holding height).
        prev_hmean, ext_l, ext_r = decoupled_impedance_delta(
            obs["policy"][s0], env.commands[s0, 2], prev_hmean, dt,
            args.kp_z, args.kd_z, args.kp_r, args.kd_r,
        )
        # Only add impedance after 0.6s settle so startup transient is clean.
        if step < round(0.6 / dt):
            ext_l.zero_()
            ext_r.zero_()
        target_p0 = base_action[s0].clone()
        target_p0[:, 0] = (target_p0[:, 0] - ext_l).clamp(-1.75, 1.75)
        target_p0[:, 2] = (target_p0[:, 2] + ext_l).clamp(-1.75, 1.75)
        target_p0[:, 1] = (target_p0[:, 1] - ext_r).clamp(-1.75, 1.75)
        target_p0[:, 3] = (target_p0[:, 3] + ext_r).clamp(-1.75, 1.75)

        exec_p0 = torch.where(use_target_rollin[:, None], target_p0, base_action[s0])
        teacher_p1 = teacher_policy(obs[s1])
        park_p3 = parking_policy(obs[s3])

        actions = torch.cat((exec_p0, base_action[s1], base_action[s2], park_p3), dim=0)

        # Record samples (with exact XZ mirror augmentation on every collected sample!).
        if step >= round(0.5 / dt) and step % 2 == 0:
            # Pool 0: disturbed + calm flat frames.
            p0_active = active[s0]
            p0_disturbed = p0_active & ((dist_recover > 0) | ((ext_l.abs() + ext_r.abs()) > 0.02))
            p0_calm = p0_active & ~p0_disturbed
            sel_d = sample_indices(p0_disturbed, 512)
            sel_c = sample_indices(p0_calm, 128)
            sel0 = torch.cat((sel_d, sel_c))
            if sel0.numel():
                sub_obs, sub_act = mirror_locomotion_data(obs=obs[sel0], actions=target_p0[sel0])
                feat = actor.actor_obs_normalizer(actor.get_actor_obs(sub_obs))
                w_base = torch.cat((
                    torch.full((sel_d.numel(),), 3.0, device=env.device),
                    torch.ones(sel_c.numel(), device=env.device),
                ))
                dist_x.append(feat.cpu())
                dist_y.append(sub_act.cpu())
                dist_w.append(torch.cat((w_base, w_base)).cpu())

            # Pool 1: terrain retention (preserve joint/model_10's 91/128 paired terrain & restore Teacher inv_stairs/rough_slope).
            sel1_local = sample_indices(active[s1], 640)
            if sel1_local.numel():
                sel1 = sel1_local + s1.start
                surf = env.surface[sel1]
                use_teacher = (surf == inv_stair_surface) | (surf == rough_slope_surface)
                tgt1 = torch.where(use_teacher[:, None], teacher_p1[sel1_local], base_action[sel1])
                sub_obs, sub_act = mirror_locomotion_data(obs=obs[sel1], actions=tgt1)
                feat = actor.actor_obs_normalizer(actor.get_actor_obs(sub_obs))
                x_pos = direction[sel1] * env.robot.get_pos()[sel1, 0]
                near_bar = (x_pos[:, None] - bar_centers).abs().amin(dim=1) <= 0.52
                w1 = torch.ones_like(x_pos)
                w1 += 6.0 * ((surf == bar_surface) & near_bar)
                w1 += 5.0 * (surf == stair_surface)
                w1 += 4.0 * (surf == inv_stair_surface)
                w1 += 3.0 * ((surf == rough_surface) | (surf == rough_slope_surface))
                terr_ids.append(torch.cat((sel1_local, sel1_local)).cpu())
                terr_x.append(feat.cpu())
                terr_y.append(sub_act.cpu())
                terr_w.append(torch.cat((w1, w1)).cpu())

            # Pool 2 (precision yaw) + Pool 3 (parking anti-push & calm settled standing).
            sel2_local = sample_indices(active[s2], 320)
            sel3_local = sample_indices(active[s3], 320)
            if sel2_local.numel() or sel3_local.numel():
                sel_yp = torch.cat((sel2_local + s2.start, sel3_local + s3.start))
                tgt_yp = torch.cat((base_action[sel2_local + s2.start], park_p3[sel3_local]), dim=0)
                sub_obs, sub_act = mirror_locomotion_data(obs=obs[sel_yp], actions=tgt_yp)
                feat = actor.actor_obs_normalizer(actor.get_actor_obs(sub_obs))
                w_p3 = torch.full((sel3_local.numel(),), 3.0 if step >= park_approach_end else 1.5, device=env.device)
                w_yp = torch.cat((torch.full((sel2_local.numel(),), 3.0, device=env.device), w_p3))
                yp_x.append(feat.cpu())
                yp_y.append(sub_act.cpu())
                yp_w.append(torch.cat((w_yp, w_yp)).cpu())

        _, _, done, extras = env.step(actions)
        pos = env.robot.get_pos()
        reached = active & ~done & (env.surface != 0) & (direction * pos[:, 0] >= COURSE_END_X)
        crossed |= reached
        active &= ~(done | reached)

        if (step + 1) % 100 == 0 or step + 1 == horizon:
            elapsed = monotonic() - started
            steps_done = total * (step + 1)
            fps = steps_done / elapsed
            print(
                f"collect={step + 1}/{horizon} active(p0={active[s0].sum().item()}/{n0}, "
                f"p1_pass={crossed[s1].sum().item()}/{n1}, p2={active[s2].sum().item()}/{n2}, "
                f"p3={active[s3].sum().item()}/{n3}) fps={fps:.0f}",
                flush=True,
            )
            if view is not None:
                view.add_metrics(
                    iteration=0, steps=steps_done, steps_per_second=fps, elapsed=elapsed,
                    reward=None, episode_length=None, value_loss=None, policy_loss=None,
                )

    # Filter Pool 1 to successful traversals only.
    t_ids = torch.cat(terr_ids)
    t_keep = crossed[s1].cpu()[t_ids]
    print(f"Pool 1 successful terrain episodes: {crossed[s1].sum().item()}/{n1}", flush=True)
    return (
        (torch.cat(dist_x), torch.cat(dist_y), torch.cat(dist_w)),
        (torch.cat(terr_x)[t_keep], torch.cat(terr_y)[t_keep], torch.cat(terr_w)[t_keep]),
        (torch.cat(yp_x), torch.cat(yp_y), torch.cat(yp_w)),
    )


def fit(args):
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    batch = load_eval_batch((args.initial, args.teacher, args.parking_ref), require_same_model=True)
    settings, run = batch.first_settings, batch.first_run
    task = settings["task"]
    locomotion = task["locomotion"]
    configure_eval_locomotion(locomotion, batch)
    locomotion["low_recovery"]["flat_episode_fraction"] = 0.0
    locomotion.update(terrain_seed=args.seed, scut_ground_compound_fraction=0.10, scut_ground_single_side_fraction=0.10)
    task["domain_randomization"].update(enabled=True, nominal_probability=0.20)

    pools = build_pools(args.num_envs)
    total_envs = sum(len(p) for p in pools)
    with ExitStack() as stack:
        use_viewer = args.live_port is not None and not args.no_viewer
        view = None if args.live_port is None else stack.enter_context(
            TrainingView(args.live_port, iterations=args.updates, robot="Wheel Leg V0.2",
                         num_envs=total_envs, fps=8, stream=False)
        )
        gs.init(backend=gs.cuda, seed=args.seed, logging_level="warning")
        stack.callback(gs.destroy)
        env = DisturbImitationEnv(
            TRAINING_DIR / run["model"], total_envs, episode_seconds=16.0,
            task_config=task, viewer=use_viewer, training_view_fps=8 if use_viewer else None,
        )
        own_policy, teacher_policy, parking_policy = load_eval_policies(env, batch)
        if view is not None:
            attach_local_view(env, view, None, 8)
        dist_data, terr_data, yp_data = collect_all(
            env, own_policy, teacher_policy, parking_policy, pools, args, view=view,
        )

        device = env.device
        dx, dy, dw = (t.to(device) for t in dist_data)
        tx, ty, tw = (t.to(device) for t in terr_data)
        yx, yy, yw = (t.to(device) for t in yp_data)
        dw = dw / dw.sum()
        tw = tw / tw.sum()
        yw = yw / yw.sum()

        actor = own_policy.__self__.actor
        actor.train()
        optimizer = torch.optim.Adam(actor.parameters(), lr=args.learning_rate)

        checkpoint = torch.load(args.initial, map_location="cpu", weights_only=True)
        checkpoint["optimizer_state_dict"]["state"] = {}
        checkpoint["infos"].pop("rma_training_state", None)
        checkpoint["infos"]["rma_disturb_imitation"] = {
            "kp_z": args.kp_z, "kd_z": args.kd_z, "kp_r": args.kp_r, "kd_r": args.kd_r,
            "initial": str(args.initial.resolve()),
            "teacher": str(args.teacher.resolve()),
            "parking_ref": str(args.parking_ref.resolve()),
        }
        snapshot = json.loads(args.initial.with_name(SNAPSHOT_NAME).read_text(encoding="utf-8"))
        snapshot["run"].update(
            init_checkpoint=str(args.initial.resolve()),
            imitation_focus="decoupled_leg_roll_impedance",
            imitation_learning_rate=args.learning_rate,
            seed=args.seed, iterations=args.updates, num_envs=total_envs,
        )
        (args.output / SNAPSHOT_NAME).write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print(
            f"Fitting disturb={len(dx)} terrain={len(tx)} yaw_park={len(yx)} samples for {args.updates} updates",
            flush=True,
        )
        started = monotonic()
        for step in range(1, args.updates + 1):
            frac = (step - 1) / max(1, args.updates - 1)
            lr_now = args.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + cos(pi * frac)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            i0 = torch.multinomial(dw, 1024, replacement=True)
            i1 = torch.multinomial(tw, 1024, replacement=True)
            i2 = torch.multinomial(yw, 1024, replacement=True)

            loss_dist = F.smooth_l1_loss(actor(dx[i0]), dy[i0], beta=0.2)
            loss_terr = F.mse_loss(actor(tx[i1]), ty[i1])
            loss_yp = F.mse_loss(actor(yx[i2]), yy[i2])
            loss = loss_dist + args.terrain_weight * loss_terr + args.yaw_park_weight * loss_yp

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            optimizer.step()

            if step % 30 == 0 or step == args.updates:
                print(
                    f"update={step:3d}/{args.updates} lr={lr_now:.2e} "
                    f"dist={loss_dist.item():.5f} terr_mse={loss_terr.item():.6f} yp_mse={loss_yp.item():.6f}",
                    flush=True,
                )
            if view is not None and (step % 10 == 0 or step == args.updates):
                view.add_metrics(
                    iteration=step, steps=len(dx) + len(tx) + len(yx), steps_per_second=None,
                    elapsed=monotonic() - started, reward=None, episode_length=None,
                    value_loss=None, policy_loss=loss_dist.item(),
                )
            if step in args.save or step == args.updates:
                checkpoint["iter"] = step
                checkpoint["model_state_dict"].update(
                    {f"actor.{k}": v.detach().cpu() for k, v in actor.state_dict().items()}
                )
                torch.save(checkpoint, args.output / f"model_{step}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--parking-ref", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=709)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--updates", type=int, default=360)
    parser.add_argument("--save", type=int, nargs="+", default=(120, 240, 360))
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--terrain-weight", type=float, default=4.0)
    parser.add_argument("--yaw-park-weight", type=float, default=4.0)
    parser.add_argument("--kp-z", type=float, default=11.0)
    parser.add_argument("--kd-z", type=float, default=1.6)
    parser.add_argument("--kp-r", type=float, default=4.0)
    parser.add_argument("--kd-r", type=float, default=0.18)
    parser.add_argument("--live-port", type=int)
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()
    fit(args)


if __name__ == "__main__":
    main()
