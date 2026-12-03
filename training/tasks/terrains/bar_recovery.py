"""Measure directed wheel clearance and sustained motion after a transverse bar."""

import torch


class BarRecovery:
    def __init__(self, env):
        self.env = env
        self.hold_steps = round(0.50 / env.control_dt)
        self.steps = env.surface.new_zeros((env.num_envs, 2))
        self.recovered = torch.zeros_like(self.steps, dtype=torch.bool)

    def reset(self, ids):
        self.steps[ids] = 0
        self.recovered[ids] = False

    def observe(self, ids, variant, reverse, valid):
        env = self.env
        sign = 1 - 2 * reverse.long()
        wheel_x = torch.stack([wheel.get_anchor_pos()[ids, 0] for wheel in env.wheels], dim=1)
        trailing_wheel = (wheel_x * sign[:, None]).amin(dim=1)
        outer_x = env.lanes.outer_bar_x
        first = torch.where(variant == 0, 0.0, -outer_x)
        half_width = trailing_wheel.new_tensor((0.10, 0.0625, 0.025))[variant]
        if getattr(env.lanes, "isolated_bars", False):
            first.zero_()
            half_width.fill_(env.lanes.hard_bar_width / 2)
        last = -first
        edge = torch.stack((first, last), dim=1)
        edge += (half_width + env.lanes.spacing + env.wheel_radius)[:, None]
        speed = env.robot.get_vel(envs_idx=ids)[:, 0] * sign
        stable = valid & (speed >= 0.10) & (env.pitch_deg[ids].abs() <= 12.0)
        holding = stable[:, None] & (trailing_wheel[:, None] >= edge)
        steps = torch.where(holding, self.steps[ids] + 1, 0)
        self.steps[ids] = steps
        self.recovered[ids] |= steps >= self.hold_steps
