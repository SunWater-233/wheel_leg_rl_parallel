"""Use the same sampled physics for corresponding cases in each policy block."""

import torch


def pair_dynamics(env, cases_per_policy, policies):
    robot = env.robot

    def pair(value):
        return value[:cases_per_policy].repeat((policies,) + (1,) * (value.ndim - 1))

    base = [robot.get_link("base_link").idx_local]
    robot.set_links_mass(pair(robot.get_links_mass(base)), base)
    robot.set_links_COM(pair(robot.get_links_COM(base)), base)
    robot.set_links_inertia(pair(robot.get_links_inertia(base)), base)
    solver = robot.solver
    friction = pair(solver.get_geoms_friction_ratio())
    solver.set_geoms_friction_ratio(friction)
    torch.testing.assert_close(solver.get_geoms_friction_ratio(), friction)
    for dofs in (env.leg_dofs, env.passive_dofs, env.spring_dofs, env.wheel_dofs):
        if len(dofs):
            robot.set_dofs_frictionloss(pair(robot.get_dofs_frictionloss(dofs)), dofs)
            robot.set_dofs_damping(pair(robot.get_dofs_damping(dofs)), dofs)
    robot.set_dofs_kp(pair(robot.get_dofs_kp(env.leg_dofs)), env.leg_dofs)
    robot.set_dofs_kv(pair(robot.get_dofs_kv(env.leg_dofs)), env.leg_dofs)
    robot.set_dofs_kv(pair(robot.get_dofs_kv(env.wheel_dofs)), env.wheel_dofs)
    robot.set_dofs_armature(pair(robot.get_dofs_armature(env.wheel_dofs)), env.wheel_dofs)
    for name in ("spring_forces", "rma_dynamics"):
        value = getattr(env, name, None)
        if value is not None:
            value.copy_(pair(value))
    actuator = getattr(env, "leg_actuator", None)
    if actuator is not None:
        for value in (actuator.kp, actuator.kv):
            value.copy_(pair(value))
    transmission = getattr(env, "wheel_transmission", None)
    if transmission is not None:
        for value in (transmission.half_gap, transmission.gain, transmission.dt_over_inertia):
            value.copy_(pair(value))


def pair_delays(env, cases_per_policy, policies):
    for name in ("leg_delay_steps", "wheel_delay_steps", "imu_obs_delay_steps", "leg_lpf_alpha"):
        value = getattr(env, name, None)
        if value is not None:
            value.copy_(value[:cases_per_policy].repeat((policies,) + (1,) * (value.ndim - 1)))
    actuator = getattr(env, "leg_actuator", None)
    if actuator is not None:
        for value in (actuator.alpha, actuator.fb_delay, actuator.vel_delay):
            value.copy_(value[:cases_per_policy].repeat((policies,) + (1,) * (value.ndim - 1)))
