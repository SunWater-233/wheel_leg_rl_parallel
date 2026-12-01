"""Sample one fixed physical domain for each Genesis environment."""

import torch


def randomize_dynamics(env, settings):
    robot = env.robot
    template = env.commands
    count = env.num_envs
    nominal = torch.rand(count, device=env.device) < settings["nominal_probability"]

    friction = template.new_tensor(settings["contact_friction"])
    buckets = torch.randint(len(friction), (count,), device=env.device)
    baseline = env.cfg["friction"]
    sampled_friction = torch.where(nominal, baseline, friction[buckets])
    ratio = sampled_friction / baseline
    # Genesis uses max(wheel, terrain) for a contact pair.
    for entity in (robot, *env.terrain_contacts):
        entity.set_friction_ratio(ratio[:, None].expand(-1, entity.n_links))

    low, high = settings["body_mass_scale"]
    scale = torch.where(nominal, 1.0, template.new_empty(count).uniform_(low, high))
    base = [robot.get_link("base_link").idx_local]
    mass = robot.get_links_mass(base)
    center = robot.get_links_COM(base)
    inertia = robot.get_links_inertia(base)
    offsets = template.new_tensor(settings["load_offsets"])
    load = offsets[torch.randint(len(offsets), (count,), device=env.device)]
    # Tie the COM shift to the signed change in mass at the sampled payload position.
    center_shift = load * ((scale - 1.0) / scale)[:, None]
    com_jitter = settings.get("com_jitter_xyz", (0.0, 0.0, 0.0))
    if any(com_jitter):
        jitter_lim = template.new_tensor(com_jitter)
        jitter = (2.0 * template.new_empty((count, 3)).uniform_(0.0, 1.0) - 1.0) * jitter_lim
        center_shift = center_shift + jitter.masked_fill(nominal[:, None], 0.0)
    robot.set_links_mass(mass * scale[:, None], base)
    robot.set_links_COM(center + center_shift[:, None, :], base)
    robot.set_links_inertia(inertia * scale[:, None, None, None], base)

    for name, dofs in (("hips", env.leg_dofs), ("passive", env.passive_dofs),
                       ("springs", env.spring_dofs), ("wheels", env.wheel_dofs)):
        group = settings[name]
        shape = (count, len(dofs))
        friction_delta = template.new_empty(shape).uniform_(*group["frictionloss_delta"])
        damping_delta = template.new_empty(shape).uniform_(*group["damping_delta"])
        frictionloss = robot.get_dofs_frictionloss(dofs) + friction_delta.masked_fill(nominal[:, None], 0.0)
        damping = robot.get_dofs_damping(dofs) + damping_delta.masked_fill(nominal[:, None], 0.0)
        robot.set_dofs_frictionloss(frictionloss.clamp_min(0.0), dofs)
        robot.set_dofs_damping(damping.clamp_min(0.0), dofs)

    spring_low, spring_high = settings.get("spring_force_scale", (1.0, 1.0))
    if (spring_low, spring_high) != (1.0, 1.0) and hasattr(env, "spring_forces"):
        spring_scale = template.new_empty((count, len(env.spring_dofs))).uniform_(spring_low, spring_high)
        spring_scale.masked_fill_(nominal[:, None], 1.0)
        env.spring_forces.mul_(spring_scale)

    kp_low, kp_high = settings.get("leg_kp_scale", (1.0, 1.0))
    if (kp_low, kp_high) != (1.0, 1.0):
        kp_scale = template.new_empty((count, len(env.leg_dofs))).uniform_(kp_low, kp_high).masked_fill(nominal[:, None], 1.0)
        robot.set_dofs_kp(robot.get_dofs_kp(env.leg_dofs) * kp_scale, env.leg_dofs)

    kv_low, kv_high = settings.get("leg_kv_scale", (1.0, 1.0))
    leg_damping_scale = torch.ones_like(scale)
    if (kv_low, kv_high) != (1.0, 1.0):
        kv_scale = template.new_empty((count, len(env.leg_dofs))).uniform_(kv_low, kv_high).masked_fill(nominal[:, None], 1.0)
        robot.set_dofs_kv(robot.get_dofs_kv(env.leg_dofs) * kv_scale, env.leg_dofs)
        leg_damping_scale = kv_scale.mean(dim=1)

    wkv_low, wkv_high = settings.get("wheel_kv_scale", (1.0, 1.0))
    wheel_damping_scale = torch.ones_like(scale)
    if (wkv_low, wkv_high) != (1.0, 1.0):
        wkv_scale = template.new_empty((count, len(env.wheel_dofs))).uniform_(wkv_low, wkv_high).masked_fill(nominal[:, None], 1.0)
        robot.set_dofs_kv(robot.get_dofs_kv(env.wheel_dofs) * wkv_scale, env.wheel_dofs)
        wheel_damping_scale = wkv_scale.mean(dim=1)

    warm_low, warm_high = settings.get("wheel_armature_scale", (1.0, 1.0))
    if (warm_low, warm_high) != (1.0, 1.0):
        warm_scale = template.new_empty((count, len(env.wheel_dofs))).uniform_(warm_low, warm_high)
        warm_scale.masked_fill_(nominal[:, None], 1.0)
        robot.set_dofs_armature(robot.get_dofs_armature(env.wheel_dofs) * warm_scale, env.wheel_dofs)

    if getattr(env, "rma_mode", "off") != "off":
        # Only left/right invariant factors are used by the mirrored policy.
        env.rma_dynamics = torch.stack((
            (scale - 1.0) * 4.0,
            center_shift[:, 0] * 40.0,
            (sampled_friction - baseline) * 2.0,
            (leg_damping_scale - 1.0) * 2.0,
            (wheel_damping_scale - 1.0) * 2.0,
        ), dim=1)
    counts = [int((sampled_friction == mu).sum()) for mu in friction]
    print(f"Domain randomization: {int(nominal.sum())}/{count} nominal; "
          f"friction bucket counts {dict(zip(settings['contact_friction'], counts))}; "
          f"base mass scale {float(scale.min()):.3f}-{float(scale.max()):.3f}; "
          f"max base COM shift {float(center_shift.norm(dim=1).max()) * 1000:.1f} mm", flush=True)
