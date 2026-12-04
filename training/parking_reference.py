"""Parking sensor features shared by the NumPy host and the Torch simulator."""

from math import pi, tau

SPEED_SCALE = 0.5
DISPLACEMENT_SCALE = 0.1
CONTEXT_WIDTH = 8
ESTIMATE_WIDTH = 3


def wrap_angle(ops, angle):
    return ops.remainder(angle + pi, tau) - pi


class ParkingReference:
    """Latch sensor angles once per stop and accumulate wrapped wheel increments."""

    def __init__(self, ops, zero_pose, wheel_position_scale=1.0):
        self.ops = ops
        self.wheel_position_scale = wheel_position_scale
        self.anchor = ops.zeros_like(zero_pose)
        self.yaw = ops.zeros_like(zero_pose[..., 0])
        self.wheel_delta = ops.zeros_like(zero_pose[..., :2])
        self.last_wheels = ops.zeros_like(self.wheel_delta)
        self.settling_wheel_speed = ops.zeros_like(self.wheel_delta)
        self.settling_pitch_rate = ops.zeros_like(self.yaw)
        self.quiet_seconds = ops.zeros_like(self.yaw)
        self.valid = self.yaw != 0.0

    def reset(self, ids=slice(None)):
        self.quiet_seconds[ids] = 0.0
        self.valid[ids] = False
        self.settling_wheel_speed[ids] = 0.0
        self.settling_pitch_rate[ids] = 0.0

    def update(self, pose, yaw, wheel_speed, pitch_rate, request, dt):
        ops = self.ops
        pitch = pose[..., -1]
        keep = (
            request & (ops.abs(pitch) < 0.26) & ops.isfinite(pose).all(axis=-1)
            & ops.isfinite(wheel_speed).all(axis=-1) & ops.isfinite(pitch_rate) & ops.isfinite(yaw)
        )
        heading_ok = ops.abs(wrap_angle(ops, yaw - self.yaw)) < 0.18
        continuing = self.valid & keep & heading_ok
        # Use only the slow component for anchor acquisition. The actor receives the full sensor history.
        blend = dt / (0.08 + dt)
        self.settling_wheel_speed = ops.where(
            keep[..., None], self.settling_wheel_speed + blend * (wheel_speed - self.settling_wheel_speed), 0.0
        )
        self.settling_pitch_rate = ops.where(
            keep, self.settling_pitch_rate + blend * (pitch_rate - self.settling_pitch_rate), 0.0
        )
        quiet = keep & (ops.abs(pitch) < 0.14) & (ops.abs(self.settling_pitch_rate) < 0.35)
        quiet = quiet & (ops.abs(self.settling_wheel_speed) < 0.09).all(axis=-1)
        self.quiet_seconds = ops.where(quiet & ~self.valid, self.quiet_seconds + dt, 0.0)
        started = self.quiet_seconds >= 0.28
        self.valid = continuing | started
        self.anchor = ops.where(started[..., None], pose, self.anchor)
        self.yaw = ops.where(started, yaw, self.yaw)
        wheels = pose[..., :2]
        increment = wrap_angle(ops, wheels - self.last_wheels) * self.wheel_position_scale
        self.wheel_delta = ops.where(continuing[..., None], self.wheel_delta + increment, 0.0)
        self.last_wheels = wheels + 0.0
        joint_delta = wrap_angle(ops, pose[..., 2:] - self.anchor[..., 2:])
        context = ops.concatenate((ops.clip(self.wheel_delta, -6.0, 6.0), joint_delta), axis=-1)
        context = ops.where(self.valid[..., None], context, 0.0)
        return ops.concatenate((context, self.valid[..., None] * ops.ones_like(context[..., :1])), axis=-1), started
