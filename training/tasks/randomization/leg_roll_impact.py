"""Short vertical and roll impulses with a flat-ground support recovery objective."""

import torch
from genesis.utils.geom import transform_by_quat
from torch.nn.functional import smooth_l1_loss


class LegRollImpact:
    def __init__(self, env, cfg):
        self.cfg = cfg
        self.dt = env.control_dt
        self.link = env.robot.get_link("base_link")
        self.wait = env.episode_length_buf.new_zeros(env.num_envs)
        self.pulse = torch.zeros_like(self.wait)
        self.recovery = torch.zeros_like(self.wait)
        self.force = env.commands.new_zeros((env.num_envs, 3))
        self.torque = torch.zeros_like(self.force)
        self.height_before = env.commands.new_zeros((env.num_envs, 2))
        self.command_before = env.commands.new_zeros(env.num_envs)
        self.pulses_per_episode = torch.zeros_like(self.command_before)
        self.peak_drop = torch.zeros_like(self.command_before)
        self.peak_roll = torch.zeros_like(self.command_before)
        self.active_ids = env.all_envs[:0]

    def _sample_steps(self, key, count):
        lo, hi = self.cfg[key]
        seconds = self.command_before.new_empty(count).uniform_(lo, hi)
        return (seconds / self.dt).round().long().clamp_min_(1)

    def reset(self, ids):
        self.wait[ids] = self._sample_steps("interval_seconds", ids.numel())
        self.pulse[ids] = 0
        self.recovery[ids] = 0
        self.pulses_per_episode[ids] = 0.0
        self.peak_drop[ids] = 0.0
        self.peak_roll[ids] = 0.0
        self.active_ids = self.active_ids[self.pulse[self.active_ids] > 0]

    def schedule(self, env, done, wheel_contacts):
        self.wait.sub_(1)
        self.pulse.sub_(1).clamp_min_(0)
        self.recovery.sub_(1).clamp_min_(0)
        eligible = (
            ~done & wheel_contacts.all(dim=1) & (env.surface == 0)
            & (env.posture[:, 0] <= 8.0) & (env.pitch_deg.abs() <= 10.0)
            & (env.height_rate.abs() <= 0.025)
            & ((env.goals[:, 2] - env.commands[:, 2]).abs() <= 0.01)
        )
        if env.recovery_fraction:
            eligible &= env.recovery_steps < 0
        ids = ((self.wait <= 0) & (self.recovery == 0) & eligible).nonzero(as_tuple=True)[0]
        if ids.numel():
            self._start(env, ids)
        self.active_ids = ((self.pulse > 0) & ~done).nonzero(as_tuple=True)[0]

    def _start(self, env, ids):
        n = ids.numel()
        cfg = self.cfg
        progress = min(1.0, env.training_iteration / cfg["ramp_updates"])
        force_low, force_high = cfg["force_n"]
        torque_low, torque_high = cfg["roll_torque_nm"]
        force = self.command_before.new_empty(n).uniform_(force_low, force_low + progress * (force_high - force_low))
        torque = self.command_before.new_empty(n).uniform_(torque_low, torque_low + progress * (torque_high - torque_low))
        mode = torch.randint(3, (n,), device=ids.device)
        side = 2.0 * torch.randint(2, (n,), device=ids.device) - 1.0
        self.force[ids, 2] = -(force * (mode != 1))
        self.torque[ids, 0] = side * torque * (mode != 0)
        self.height_before[ids] = env.measured_heights[ids]
        self.command_before[ids] = env.commands[ids, 2]
        self.pulse[ids] = self._sample_steps("duration_seconds", n)
        self.recovery[ids] = self.pulse[ids] + round(cfg["recovery_seconds"] / self.dt)
        self.wait[ids] = self._sample_steps("interval_seconds", n)
        self.pulses_per_episode[ids] += 1.0

    def apply(self):
        ids = self.active_ids
        if ids.numel():
            torque_world = transform_by_quat(self.torque[ids], self.link.get_quat(envs_idx=ids).contiguous())
            self.link.apply_external_wrench(self.force[ids, None], torque_world[:, None], envs_idx=ids)

    def cost(self, env, ang_vel, gravity, wheel_contact):
        during = self.recovery > 0
        commanded_delta = env.commands[:, 2] - self.command_before
        hold_height = during & (commanded_delta.abs() <= 0.01)
        drop = self.height_before + commanded_delta[:, None] - env.measured_heights
        self.peak_drop.copy_(torch.maximum(self.peak_drop, drop.max(dim=1).values * hold_height))
        roll_angle = torch.atan2(gravity[:, 1], -gravity[:, 2])
        self.peak_roll.copy_(torch.maximum(self.peak_roll, roll_angle.abs() * during))

        deficit = (drop - 0.008).clamp_min(0.0) / 0.03
        mean_deficit = (drop.mean(dim=1) - 0.008).clamp_min(0.0) / 0.03
        per_leg = smooth_l1_loss(deficit, torch.zeros_like(deficit), reduction="none")
        mean_cost = smooth_l1_loss(mean_deficit, torch.zeros_like(mean_deficit), reduction="none")
        height_cost = (
            self.cfg["mean_height_weight"] * mean_cost * wheel_contact.all(dim=1)
            + self.cfg["loaded_leg_weight"] * (per_leg * wheel_contact).max(dim=1).values
        )
        roll_cost = smooth_l1_loss(roll_angle / 0.05, torch.zeros_like(roll_angle), reduction="none")
        roll_rate = ang_vel[:, 0] / 0.8
        roll_cost += 0.5 * smooth_l1_loss(roll_rate, torch.zeros_like(roll_rate), reduction="none")
        return hold_height * height_cost + self.cfg["roll_weight"] * during * wheel_contact.any(dim=1) * roll_cost

    def episode_metrics(self, ids):
        count = self.pulses_per_episode[ids]
        impacted = count > 0.0
        denom = impacted.sum().clamp_min(1)
        return {
            "Impact/pulses_per_episode": count.mean(),
            "Impact/max_leg_drop_mm": 1000.0 * self.peak_drop[ids].sum() / denom,
            "Impact/peak_roll_deg": torch.rad2deg(self.peak_roll[ids]).sum() / denom,
        }
