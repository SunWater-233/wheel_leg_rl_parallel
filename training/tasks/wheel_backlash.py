"""A wheel-side equivalent motor inertia and a unilateral gear clearance."""

from math import pi

import torch


def transmitted_torque(relative_angle, relative_speed, half_gap, stiffness, damping):
    flank = relative_angle.sign()
    penetration = relative_angle.abs() - half_gap
    force = stiffness * penetration + damping * flank * relative_speed
    clearance_torque = flank * force.clamp_min(0.0).masked_fill(penetration < 0.0, 0.0)
    compliant_torque = stiffness * relative_angle + damping * relative_speed
    return torch.where(half_gap > 0.0, clearance_torque, compliant_torque)


class WheelBacklash:
    def __init__(self, env, clearance_deg):
        self.robot = env.robot
        self.dofs = env.wheel_dofs
        self.direction = env.wheel_direction
        self.dt = env.physics_dt
        self.limit = env.wheel_torque_limit
        self.target = env.commands.new_zeros((env.num_envs, 2))
        # Full flank-to-flank clearance in output-equivalent angle units.
        clearance = torch.as_tensor(clearance_deg, dtype=self.target.dtype, device=self.target.device)
        if clearance.ndim == 1:
            clearance = clearance[:, None]
        self.half_gap = (clearance * (pi / 360.0)).expand_as(self.target).clone()
        self.powered = torch.ones((env.num_envs, 1), device=self.target.device, dtype=torch.bool)
        self.position = torch.zeros_like(self.target)
        self.velocity = torch.zeros_like(self.target)
        self.gain = self.robot.get_dofs_kv(self.dofs).expand_as(self.target).clone()
        inertia = self.robot.get_dofs_armature(self.dofs).expand_as(self.target).clone()
        if bool((inertia <= 0.0).any()):
            raise ValueError("Wheel backlash requires positive wheel armature for the reflected rotor inertia")
        self.dt_over_inertia = self.dt / inertia
        # This sweep varies clearance. Contact compliance values are model assumptions.
        self.stiffness = 320.0
        self.damping = 0.9
        self.robot.set_dofs_armature([0.0, 0.0], self.dofs)
        self.reset(env.all_envs)

    def reset(self, ids):
        self.position[ids] = self.robot.get_dofs_position(self.dofs, envs_idx=ids) * self.direction
        self.velocity[ids] = self.robot.get_dofs_velocity(self.dofs, envs_idx=ids) * self.direction
        self.target[ids] = 0.0
        self.powered[ids] = True

    def apply(self):
        wheel_angle = self.robot.get_dofs_position(self.dofs) * self.direction
        wheel_speed = self.robot.get_dofs_velocity(self.dofs) * self.direction
        torque = transmitted_torque(
            self.position - wheel_angle, self.velocity - wheel_speed, self.half_gap, self.stiffness, self.damping
        ).clamp(-self.limit, self.limit)
        drive = (self.gain * (self.target - self.velocity)).clamp(-self.limit, self.limit)
        self.velocity.copy_(torch.where(self.powered, self.velocity + (drive - torque) * self.dt_over_inertia, wheel_speed))
        self.position.copy_(torch.where(self.powered, self.position + self.velocity * self.dt, wheel_angle))
        self.robot.control_dofs_force(torque.masked_fill(~self.powered, 0.0) * self.direction, self.dofs)
