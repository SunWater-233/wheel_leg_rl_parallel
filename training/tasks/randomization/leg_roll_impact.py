"""Flat-ground support loads and their recovery objective."""

import torch
from genesis.utils.geom import transform_by_quat
from scipy.signal import butter
from torch.nn.functional import smooth_l1_loss


def apply_angular_kick(robot, base_dofs, ids, roll, pitch):
    """Apply a short impulse as a body-frame angular velocity change."""
    spin = torch.stack((roll, pitch, torch.zeros_like(roll)), dim=1)
    velocity = robot.get_dofs_velocity(base_dofs, envs_idx=ids)
    velocity[:, 3:6] += transform_by_quat(spin, robot.get_quat(envs_idx=ids).contiguous())
    robot.set_dofs_velocity(velocity, base_dofs, envs_idx=ids)


class LegRollImpact:
    def __init__(self, env, cfg):
        self.cfg = cfg
        self.dt = env.control_dt
        self.link = env.robot.get_link("base_link")
        self.wait = env.episode_length_buf.new_zeros(env.num_envs)
        self.pulse = torch.zeros_like(self.wait)
        self.duration = torch.zeros_like(self.wait)
        self.rise_steps = torch.ones_like(self.wait)
        self.fall_steps = torch.ones_like(self.wait)
        self.recovery = torch.zeros_like(self.wait)
        self.participates = torch.ones_like(self.wait, dtype=torch.bool)
        self.force = env.commands.new_zeros((env.num_envs, 3))
        self.torque = torch.zeros_like(self.force)
        self.height_before = env.commands.new_zeros((env.num_envs, 2))
        self.command_before = env.commands.new_zeros(env.num_envs)
        self.last_roll = torch.zeros_like(self.command_before)
        self.roll_before = torch.zeros_like(self.command_before)
        self.last_gap = torch.zeros_like(self.command_before)
        self.pulses_per_episode = torch.zeros_like(self.command_before)
        self.peak_drop = torch.zeros_like(self.command_before)
        self.peak_roll = torch.zeros_like(self.command_before)
        self.active_ids = env.all_envs[:0]
        self.band_power = None
        if cfg["support_power_weight"]:
            numerator, denominator = butter(1, (7.0, 16.0), btype="bandpass", fs=1.0 / self.dt)
            self.b0, _, self.b2 = numerator.tolist()
            _, self.a1, self.a2 = denominator.tolist()
            self.z1 = env.commands.new_zeros((env.num_envs, 8))
            self.z2 = torch.zeros_like(self.z1)
            self.band_power = torch.zeros_like(self.command_before)

    def _sample_steps(self, key, count):
        lo, hi = self.cfg[key]
        seconds = self.command_before.new_empty(count).uniform_(lo, hi)
        return (seconds / self.dt).round().long().clamp_min_(1)

    def reset(self, ids):
        self.wait[ids] = self._sample_steps("interval_seconds", ids.numel())
        if self.cfg["episode_fraction"] < 1.0:
            self.participates[ids] = torch.rand(ids.numel(), device=ids.device) < self.cfg["episode_fraction"]
        self.pulse[ids] = 0
        self.recovery[ids] = 0
        self.pulses_per_episode[ids] = 0.0
        self.peak_drop[ids] = 0.0
        self.peak_roll[ids] = 0.0
        self.active_ids = self.active_ids[self.pulse[self.active_ids] > 0]
        if self.band_power is not None:
            self.z1[ids] = 0
            self.z2[ids] = 0
            self.band_power[ids] = 0

    def schedule(self, env, done, wheel_contacts):
        self.wait.sub_(1)
        self.pulse.sub_(1).clamp_min_(0)
        self.recovery.sub_(1).clamp_min_(0)
        eligible = (
            self.participates & ~done & wheel_contacts.all(dim=1) & (env.surface == 0)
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
        horizontal_max = cfg["horizontal_force_n"]
        kick_low, kick_high = cfg["angular_kick_rad_s"]
        kick_mode = 3 + bool(horizontal_max)
        mode = torch.randint(kick_mode + bool(kick_high), (n,), device=ids.device)
        side = 2.0 * torch.randint(2, (n,), device=ids.device) - 1.0
        self.force[ids, 2] = -force * ((mode == 0) | (mode == 2))
        self.torque[ids, 0] = side * torque * ((mode == 1) | (mode == 2))
        if horizontal_max:
            direction = torch.rand(n, device=ids.device) * (2.0 * torch.pi)
            magnitude = horizontal_max * (0.5 + 0.5 * torch.rand_like(direction) * progress) * (mode == 3)
            self.force[ids, :2] = magnitude[:, None] * torch.stack((direction.cos(), direction.sin()), dim=1)
        self.height_before[ids] = env.measured_heights[ids]
        self.command_before[ids] = env.commands[ids, 2]
        self.roll_before[ids] = self.last_roll[ids]
        duration = self._sample_steps("duration_seconds", n)
        if cfg["sustained_fraction"]:
            sustained = torch.rand(n, device=ids.device) < cfg["sustained_fraction"]
            duration = torch.where(sustained, self._sample_steps("sustained_duration_seconds", n), duration)
        if kick_high:
            kick_rows = (mode == kick_mode).nonzero(as_tuple=True)[0]
            if kick_rows.numel():
                magnitude = self.command_before.new_empty(kick_rows.numel()).uniform_(
                    kick_low, kick_low + progress * (kick_high - kick_low))
                angle = torch.rand_like(magnitude) * 1.4 - 0.7
                apply_angular_kick(env.robot, env.base_dofs, ids[kick_rows],
                                   magnitude * angle.cos() * side[kick_rows], magnitude * angle.sin())
            duration = duration.masked_fill(mode == kick_mode, 0)
        if cfg["support_recovery_weight"]:
            ramps = torch.rand((2, n), device=ids.device) * 0.35 * duration
            rise, fall = ramps.round().long().clamp_min_(1).unbind()
            self.rise_steps[ids] = rise
            self.fall_steps[ids] = fall
        self.duration[ids] = duration
        self.pulse[ids] = duration
        self.recovery[ids] = self.pulse[ids] + round(cfg["recovery_seconds"] / self.dt)
        self.wait[ids] = self._sample_steps("interval_seconds", n)
        self.pulses_per_episode[ids] += 1.0

    def apply(self):
        ids = self.active_ids
        if ids.numel():
            elapsed = self.duration[ids] - self.pulse[ids] + 1
            envelope = torch.minimum(elapsed / self.rise_steps[ids], self.pulse[ids] / self.fall_steps[ids])
            scale = envelope.clamp_max_(1.0)[:, None]
            torque_world = transform_by_quat(scale * self.torque[ids], self.link.get_quat(envs_idx=ids).contiguous())
            self.link.apply_external_wrench((scale * self.force[ids])[:, None, :], torque_world[:, None], envs_idx=ids)

    def cost(self, env, ang_vel, gravity, wheel_contact, torque=None, velocity=None):
        during = self.recovery > 0
        commanded_delta = env.commands[:, 2] - self.command_before
        hold_height = during & (commanded_delta.abs() <= 0.01)
        drop = self.height_before + commanded_delta[:, None] - env.measured_heights
        self.peak_drop.copy_(torch.maximum(self.peak_drop, drop.max(dim=1).values * hold_height))
        roll_angle = torch.atan2(gravity[:, 1], -gravity[:, 2])
        self.peak_roll.copy_(torch.maximum(self.peak_roll, roll_angle.abs() * during))
        if self.cfg["support_recovery_weight"]:
            cost = self._support_cost(drop, roll_angle, ang_vel[:, 0], wheel_contact)
            if self.band_power is not None:
                cost += self._rebound_power_cost(torque, velocity)
            return cost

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

    def _support_cost(self, drop, roll, roll_rate, wheel_contact):
        loaded = self.pulse > 0
        recovering = (self.recovery > 0) & ~loaded
        common = drop.mean(dim=1)
        gap = drop[:, 0] - drop[:, 1]
        gap_rate = (gap - self.last_gap) / self.dt
        self.last_gap.copy_(gap)
        self.last_roll.copy_(roll)

        # Use the pre-load stance as the local reference and follow height command changes.
        supported = (common.abs() - 0.015).clamp_min(0.0) / 0.04
        supported += 0.5 * (gap.abs() - 0.015).clamp_min(0.0) / 0.04
        settled = (common.abs() + 0.5 * gap.abs()) / 0.03
        settled += 0.4 * gap_rate.abs() / 0.5
        settled += 0.4 * roll_rate.abs() / 1.0
        posture = 0.35 * (roll - self.roll_before).abs() / 0.08
        support_loss = 0.25 * (~wheel_contact).float().mean(dim=1)
        cost = loaded * supported + recovering * settled + (loaded | recovering) * (posture + support_loss)
        return self.cfg["support_recovery_weight"] * cost.clamp_max(2.0)

    def _rebound_power_cost(self, torque, velocity):
        sample = torch.cat((torque, velocity), dim=1)
        filtered = self.b0 * sample + self.z1
        self.z1.copy_(self.z2 - self.a1 * filtered)
        self.z2.copy_(self.b2 * sample - self.a2 * filtered)
        tau, speed = filtered.split(4, dim=1)
        self.band_power.lerp_((tau * speed).sum(dim=1), self.dt / (self.dt + 0.075))
        # The initial support correction is allowed before scoring repeated positive work.
        late_start = round((self.cfg["recovery_seconds"] - 0.12) / self.dt)
        late = (self.recovery > 0) & (self.pulse == 0) & (self.recovery <= late_start)
        return self.cfg["support_power_weight"] * late * (self.band_power / 8.0).clamp(0.0, 1.0)

    def episode_metrics(self, ids):
        count = self.pulses_per_episode[ids]
        impacted = count > 0.0
        denom = impacted.sum().clamp_min(1)
        return {
            "Impact/pulses_per_episode": count.mean(),
            "Impact/max_leg_drop_mm": 1000.0 * self.peak_drop[ids].sum() / denom,
            "Impact/peak_roll_deg": torch.rad2deg(self.peak_roll[ids]).sum() / denom,
        }
