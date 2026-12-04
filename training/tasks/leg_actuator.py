"""Explicit 500 Hz leg PD torque loop with first-order torque lag and feedback delay."""

import torch


def torque_step_update(torque, target, q_fb, dq_fb, kp, kv, limit, alpha, powered):
    """Advance one 500 Hz pure-torque PD step with first-order actuator torque lag."""
    tau_pd = (kp * (target - q_fb) - kv * dq_fb).clamp(-limit, limit)
    updated = torque + alpha * (tau_pd - torque)
    return updated.masked_fill(~powered, 0.0)


class LegTorqueActuator:
    """Explicit 500 Hz MCU pure-torque PD + motor torque LPF + encoder/velocity lag."""

    def __init__(self, env, tau_lpf_range, fb_delay_range=(0, 0), vel_delay_range=(0, 0)):
        self.env = env
        self.robot = env.robot
        self.dofs = env.leg_dofs
        self.dt = env.physics_dt
        self.limit = env.leg_torque_limit
        self.tau_bounds = (float(tau_lpf_range[0]), float(tau_lpf_range[1]))
        self.fb_bounds = (int(fb_delay_range[0]), int(fb_delay_range[1]))
        self.vel_bounds = (int(vel_delay_range[0]), int(vel_delay_range[1]))

        self.target = env.commands.new_zeros((env.num_envs, 4))
        self.torque = torch.zeros_like(self.target)
        self.powered = torch.ones((env.num_envs, 1), device=self.target.device, dtype=torch.bool)
        self.alpha = torch.ones((env.num_envs, 1), device=self.target.device, dtype=self.target.dtype)
        self.fb_delay = torch.zeros(env.num_envs, device=self.target.device, dtype=torch.long)
        self.vel_delay = torch.zeros(env.num_envs, device=self.target.device, dtype=torch.long)

        # Capture domain-randomized leg PD gains before disabling Genesis implicit PD.
        self.kp = self.robot.get_dofs_kp(self.dofs).expand_as(self.target).clone()
        self.kv = self.robot.get_dofs_kv(self.dofs).expand_as(self.target).clone()
        self.robot.set_dofs_kp([0.0] * 4, self.dofs)
        self.robot.set_dofs_kv([0.0] * 4, self.dofs)

        self.buf_len = self.fb_bounds[1] + self.vel_bounds[1] + 1
        self.q_hist = env.commands.new_zeros((env.num_envs, self.buf_len, 4))
        self.dq_hist = env.commands.new_zeros((env.num_envs, self.buf_len, 4))
        self.ptr = 0
        self.env_indices = env.all_envs
        self.reset(env.all_envs)

    def reset(self, ids):
        if ids.numel() == 0:
            return
        randomize = getattr(self.env, "auto_commands", True)
        t_lo, t_hi = self.tau_bounds
        if randomize and t_hi > t_lo:
            tau_s = self.target.new_empty((ids.numel(), 1)).uniform_(t_lo, t_hi)
        else:
            tau_s = self.target.new_full((ids.numel(), 1), 0.5 * (t_lo + t_hi))
        self.alpha[ids] = torch.where(tau_s > 0.0, self.dt / (tau_s + self.dt), torch.ones_like(tau_s))

        fb_lo, fb_hi = self.fb_bounds
        if randomize and fb_hi > fb_lo:
            self.fb_delay[ids] = torch.randint(fb_lo, fb_hi + 1, (ids.numel(),), device=self.target.device)
        else:
            self.fb_delay[ids] = (fb_lo + fb_hi) // 2

        v_lo, v_hi = self.vel_bounds
        if randomize and v_hi > v_lo:
            self.vel_delay[ids] = torch.randint(v_lo, v_hi + 1, (ids.numel(),), device=self.target.device)
        else:
            self.vel_delay[ids] = (v_lo + v_hi) // 2

        q_now = self.robot.get_dofs_position(self.dofs, envs_idx=ids)
        self.q_hist[ids] = q_now[:, None, :]
        self.dq_hist[ids] = 0.0
        self.torque[ids] = 0.0
        self.target[ids] = q_now + self.env.leg_bias
        self.powered[ids] = True

    def apply(self):
        self.q_hist[:, self.ptr] = self.robot.get_dofs_position(self.dofs)
        self.dq_hist[:, self.ptr] = self.robot.get_dofs_velocity(self.dofs)
        if self.buf_len == 1:
            q_fb = self.q_hist[:, 0]
            dq_fb = self.dq_hist[:, 0]
        else:
            q_idx = (self.ptr - self.fb_delay) % self.buf_len
            dq_idx = (self.ptr - self.fb_delay - self.vel_delay) % self.buf_len
            q_fb = self.q_hist[self.env_indices, q_idx]
            dq_fb = self.dq_hist[self.env_indices, dq_idx]
        self.ptr = (self.ptr + 1) % self.buf_len
        self.torque.copy_(
            torque_step_update(
                self.torque, self.target, q_fb, dq_fb, self.kp, self.kv, self.limit, self.alpha, self.powered
            )
        )
        self.robot.control_dofs_force(self.torque, self.dofs)
