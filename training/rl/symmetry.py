"""Exact left-right (XZ sagittal-plane) mirror symmetry augmentation for V0.2 Wheel-Leg PPO.

In unified +Y policy coordinates (where `LEG_SIGNS` and `WHEEL_SIGNS` already orient both sides
around +Y so forward pitch/roll has the same sign on left and right):
- Reflecting across the XZ plane (y -> -y) negates lateral/yaw/roll quantities:
    cmd_wz, gyro_x, gyro_z, grav_y, base_vy
- And swaps left/right joint, action, leg-height, wheel-contact, and wheel-track terrain channels
  without changing their unified +Y signs.

Compatible with RSL-RL's `PPO(..., symmetry_cfg=...)` data augmentation and mirror loss hooks.
"""

from __future__ import annotations

from tensordict import TensorDict
import torch

# 28D WheelLegLocomotionEnv single-frame observation layout:
# [0:4]   cmd_vx, cmd_wz, cmd_height*5, height_rate
# [4:7]   gyro_x, gyro_y, gyro_z
# [7:10]  grav_x, grav_y, grav_z
# [10:14] q_err: hip_L, hip_R, hipknee_L, hipknee_R
# [14:20] dq*0.1: hip_L, hip_R, hipknee_L, hipknee_R, wheel_L, wheel_R
# [20:26] last_actions: hip_L, hip_R, hipknee_L, hipknee_R, wheel_L, wheel_R
# [26:28] leg_heights*5: L, R
POLICY_28_PERM = (
    0, 1, 2, 3,
    4, 5, 6,
    7, 8, 9,
    11, 10, 13, 12,
    15, 14, 17, 16, 19, 18,
    21, 20, 23, 22, 25, 24,
    27, 26,
)
POLICY_28_SIGN = (
    1.0, -1.0, 1.0, 1.0,
    -1.0, 1.0, -1.0,
    1.0, -1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0,
)

# 26D FlatEnv single-frame observation layout (no height_rate; single scalar height):
POLICY_26_PERM = (
    0, 1, 2,
    3, 4, 5,
    6, 7, 8,
    10, 9, 12, 11,
    14, 13, 16, 15, 18, 17,
    20, 19, 22, 21, 24, 23,
    25,
)
POLICY_26_SIGN = (
    1.0, -1.0, 1.0,
    -1.0, 1.0, -1.0,
    1.0, -1.0, 1.0,
    1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0,
)

# 6D unified action layout: [hip_L, hip_R, hipknee_L, hipknee_R, wheel_L, wheel_R]
ACTION_6_PERM = (1, 0, 3, 2, 5, 4)

# 3D body-frame linear velocity: [vx, vy, vz] -> [+vx, -vy, +vz]
LIN_VEL_3_SIGN = (1.0, -1.0, 1.0)


def mirror_policy_frame(frame: torch.Tensor) -> torch.Tensor:
    """Mirror a (..., 28) locomotion or (..., 26) flat policy observation frame."""
    dim = frame.shape[-1]
    if dim == 28:
        perm, sign = POLICY_28_PERM, POLICY_28_SIGN
    elif dim == 26:
        perm, sign = POLICY_26_PERM, POLICY_26_SIGN
    else:
        raise ValueError(f"Unsupported policy observation dimension for left-right mirroring: {dim}")
    idx = torch.tensor(perm, dtype=torch.long, device=frame.device)
    signs = frame.new_tensor(sign)
    return frame.index_select(-1, idx) * signs


def mirror_policy_history(history: torch.Tensor, frame_dim: int = 28) -> torch.Tensor:
    """Mirror flattened history tensor of shape (B, (H-1) * frame_dim)."""
    if history.shape[-1] % frame_dim != 0:
        raise ValueError(f"policy_history width {history.shape[-1]} is not divisible by frame_dim={frame_dim}")
    steps = history.shape[-1] // frame_dim
    reshaped = history.reshape(*history.shape[:-1], steps, frame_dim)
    return mirror_policy_frame(reshaped).reshape_as(history)


def mirror_critic_obs(critic: torch.Tensor, policy_dim: int = 28) -> torch.Tensor:
    """Mirror critic observation: [clean_policy (28|26), lin_vel (3), optional terrain (2 + 2*S)]."""
    if critic.shape[-1] < policy_dim + 3:
        raise ValueError(f"Critic observation width {critic.shape[-1]} is smaller than {policy_dim + 3}")
    mirrored_policy = mirror_policy_frame(critic[..., :policy_dim])
    lin_vel_signs = critic.new_tensor(LIN_VEL_3_SIGN)
    mirrored_vel = critic[..., policy_dim : policy_dim + 3] * lin_vel_signs
    if critic.shape[-1] == policy_dim + 3:
        return torch.cat((mirrored_policy, mirrored_vel), dim=-1)

    terrain = critic[..., policy_dim + 3 :]
    if terrain.shape[-1] < 2 or (terrain.shape[-1] - 2) % 2 != 0:
        raise ValueError(f"Unsupported critic terrain observation width for mirroring: {terrain.shape[-1]}")
    contacts_swapped = terrain[..., [1, 0]]
    scans = terrain[..., 2:]
    half = scans.shape[-1] // 2
    scans_swapped = torch.cat((scans[..., half:], scans[..., :half]), dim=-1)
    return torch.cat((mirrored_policy, mirrored_vel, contacts_swapped, scans_swapped), dim=-1)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    """Mirror 6D unified actions [hip_L, hip_R, hipknee_L, hipknee_R, wheel_L, wheel_R]."""
    if actions.shape[-1] != 6:
        raise ValueError(f"Expected 6D actions for left-right mirroring, got {actions.shape[-1]}")
    idx = torch.tensor(ACTION_6_PERM, dtype=torch.long, device=actions.device)
    return actions.index_select(-1, idx)


def mirror_locomotion_data(
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
    env=None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """RSL-RL `data_augmentation_func` returning [original, left-right mirrored] pairs."""
    del env
    obs_out = None
    if obs is not None:
        policy_dim = obs["policy"].shape[-1] if "policy" in obs.keys() else 28
        mirrored: dict[str, torch.Tensor] = {}
        for key, value in obs.items():
            if key == "policy":
                mirrored[key] = mirror_policy_frame(value)
            elif key in ("policy_history", "rma_history"):
                mirrored[key] = mirror_policy_history(value, frame_dim=policy_dim)
            elif key == "critic":
                mirrored[key] = mirror_critic_obs(value, policy_dim=policy_dim)
            elif key == "parking_context":
                mirrored[key] = value[..., [1, 0, 3, 2, 5, 4, 6, 7]]
            elif key in ("body_forward_speed", "parking_target", "rma_factors", "rma_action_mask", "support_active"):
                mirrored[key] = value.clone()
            else:
                raise ValueError(f"Unsupported observation group for left-right mirroring: {key!r}")
        obs_out = TensorDict(
            {key: torch.cat((obs[key], mirrored[key]), dim=0) for key in obs.keys()},
            batch_size=[2 * obs.batch_size[0]],
            device=obs.device,
        )

    actions_out = None
    if actions is not None:
        actions_out = torch.cat((actions, mirror_actions(actions)), dim=0)

    return obs_out, actions_out
