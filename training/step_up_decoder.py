"""Shared V0.2 Stage 05 closed-chain step-up leg decoder and 2027 firmware VMC helpers.

Used identically across training (`tasks/locomotion_env.py`), paired evaluation
(`eval/step_up.py`), bundle export (`deploy/host/export_policy.py`), and Host
deployment (`deploy/host/policy_runtime.py`). Pure NumPy at import time; PyTorch
helpers take torch tensors directly without requiring torch on pure-NumPy hosts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

# Exact kinematics constants from 2027_normal_wheel_legged_infantry/chassis/Application/Config/Inc/robot_param.h
L1_LEN = 0.21
L2_LEN = 0.25
PHI1_OFFSET_RAD = 3.7034272
PHI4_OFFSET_RAD = 2.05919436
# Policy-order [hip_L, hip_R, hipknee_L, hipknee_R] zero offsets from deploy/host/configs/joint_calibration.json
DEFAULT_LEG_ZERO_OFFSET_POL = (-0.5823, -0.5823, -0.5830, -0.5830)
# Gas spring constants from robot_param.h
SPRING_LENGTH1 = 0.21
SPRING_LENGTH2 = 0.04476
SPRING_LENGTH3 = 0.04476
SPRING_BETA_RAD = 1.29
SPRING_FORCE_N = 200.0


def _alpha_from_l0(l0: float) -> float:
    cos_a = max(-0.9999, min(0.9999, (L1_LEN * L1_LEN + l0 * l0 - L2_LEN * L2_LEN) / (2.0 * L1_LEN * l0)))
    return math.acos(cos_a)


def wrap_pi_np(angle: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(angle, dtype=np.float64)
    return arr - (2.0 * math.pi) * np.round(arr / (2.0 * math.pi))


@dataclass(frozen=True)
class StepUpDecoderSpec:
    """Shared contract for Stage 05 bounded closed-chain step-up leg decoding."""

    enabled: bool = False
    leg_action_scale: float = 0.35
    hip_offset_bounds: tuple[float, float] = (-0.65, 1.75)
    hipknee_offset_bounds: tuple[float, float] = (-1.25, 1.25)
    l0_bounds: tuple[float, float] = (0.148, 0.340)
    max_target_theta_deg: float = 75.0
    max_target_rate_rad_s: float = 14.0
    leg_zero_offset_pol: tuple[float, float, float, float] = DEFAULT_LEG_ZERO_OFFSET_POL

    @property
    def alpha_min(self) -> float:
        # Larger L0 corresponds to smaller half-spread alpha.
        return _alpha_from_l0(self.l0_bounds[1])

    @property
    def alpha_max(self) -> float:
        # Smaller L0 corresponds to larger half-spread alpha.
        return _alpha_from_l0(self.l0_bounds[0])

    @property
    def max_target_theta_rad(self) -> float:
        return math.radians(self.max_target_theta_deg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "leg_action_scale": float(self.leg_action_scale),
            "hip_offset_bounds": [float(self.hip_offset_bounds[0]), float(self.hip_offset_bounds[1])],
            "hipknee_offset_bounds": [float(self.hipknee_offset_bounds[0]), float(self.hipknee_offset_bounds[1])],
            "l0_bounds": [float(self.l0_bounds[0]), float(self.l0_bounds[1])],
            "max_target_theta_deg": float(self.max_target_theta_deg),
            "max_target_rate_rad_s": float(self.max_target_rate_rad_s),
            "leg_zero_offset_pol": [float(v) for v in self.leg_zero_offset_pol],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "StepUpDecoderSpec":
        if not raw or not raw.get("enabled", False):
            return cls(enabled=False)
        hip_b = raw.get("hip_offset_bounds", (-0.65, 1.75))
        hk_b = raw.get("hipknee_offset_bounds", (-1.25, 1.25))
        l0_b = raw.get("l0_bounds", (0.148, 0.340))
        zeros = raw.get("leg_zero_offset_pol", DEFAULT_LEG_ZERO_OFFSET_POL)
        return cls(
            enabled=True,
            leg_action_scale=float(raw.get("leg_action_scale", 0.35)),
            hip_offset_bounds=(float(hip_b[0]), float(hip_b[1])),
            hipknee_offset_bounds=(float(hk_b[0]), float(hk_b[1])),
            l0_bounds=(float(l0_b[0]), float(l0_b[1])),
            max_target_theta_deg=float(raw.get("max_target_theta_deg", 75.0)),
            max_target_rate_rad_s=float(raw.get("max_target_rate_rad_s", 14.0)),
            leg_zero_offset_pol=(float(zeros[0]), float(zeros[1]), float(zeros[2]), float(zeros[3])),
        )


# ---------------------------------------------------------------------------
# Pure-NumPy VMC Kinematics, Support Force Estimator, and Decoder
# ---------------------------------------------------------------------------
def vmc_from_fw_angles_np(
    q_phi1: np.ndarray | float,
    q_phi4: np.ndarray | float,
    pitch_rad: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of 2027 Leg_ForwardKinematics: returns (L0, swing, theta, height, jaco[... , 4])."""
    phi1 = wrap_pi_np(PHI1_OFFSET_RAD + np.asarray(q_phi1, dtype=np.float64))
    phi4 = wrap_pi_np(PHI4_OFFSET_RAD + np.asarray(q_phi4, dtype=np.float64))
    xb = L1_LEN * np.cos(phi1)
    yb = L1_LEN * np.sin(phi1)
    xd = L1_LEN * np.cos(phi4)
    yd = L1_LEN * np.sin(phi4)
    a0 = 2.0 * L2_LEN * (xd - xb)
    b0 = 2.0 * L2_LEN * (yd - yb)
    c0 = (xd - xb) ** 2 + (yd - yb) ** 2
    disc = np.maximum(a0 * a0 + b0 * b0 - c0 * c0, 0.0)
    phi2 = 2.0 * np.arctan2(b0 + np.sqrt(disc), a0 + c0)
    xc = xb + L2_LEN * np.cos(phi2)
    yc = yb + L2_LEN * np.sin(phi2)
    phi0 = np.arctan2(yc, xc)
    l0 = np.hypot(xc, yc)
    phi3 = np.arctan2(yc - yd, xc - xd)
    swing = wrap_pi_np(phi0 - 0.5 * math.pi)
    theta = wrap_pi_np(swing + np.asarray(pitch_rad, dtype=np.float64))
    height = l0 * np.cos(theta)

    sin_32 = np.sin(phi3 - phi2)
    safe_sin = np.where(np.abs(sin_32) < 1e-6, np.where(sin_32 >= 0.0, 1e-6, -1e-6), sin_32)
    safe_l0 = np.maximum(l0, 1e-4)
    tmp = L1_LEN / safe_sin
    tmp_l0 = tmp / safe_l0
    sin_12 = np.sin(phi1 - phi2)
    sin_34 = np.sin(phi3 - phi4)
    j0 = tmp * np.sin(phi0 - phi3) * sin_12
    j1 = tmp_l0 * np.cos(phi0 - phi3) * sin_12
    j2 = tmp * np.sin(phi0 - phi2) * sin_34
    j3 = tmp_l0 * np.cos(phi0 - phi2) * sin_34
    jaco = np.stack((j0, j1, j2, j3), axis=-1)
    return l0, swing, theta, height, jaco


def vmc_from_unified_legs_np(
    q_sim_u: np.ndarray,
    pitch_rad: np.ndarray | float,
    leg_zero_offset_pol: tuple[float, float, float, float] = DEFAULT_LEG_ZERO_OFFSET_POL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (L0, swing, theta, height) each shaped [..., 2] from unified sim leg angles [..., 4]."""
    q_u = np.asarray(q_sim_u, dtype=np.float64)
    zeros = np.asarray(leg_zero_offset_pol, dtype=np.float64)
    q_fw = wrap_pi_np(zeros + q_u)
    p = np.asarray(pitch_rad, dtype=np.float64)
    if p.ndim < q_fw.ndim:
        p = p[..., None]
    l0, swing, theta, height, _ = vmc_from_fw_angles_np(q_fw[..., 0:2], q_fw[..., 2:4], p)
    return l0, swing, theta, height


def estimate_leg_support_force_np(
    q_fw_legs: np.ndarray,
    tau_fw_legs: np.ndarray,
    pitch_rad: float,
    *,
    spring_force_n: float = SPRING_FORCE_N,
) -> tuple[float, float]:
    """Exact mirror of 2027 Leg_GroundDetect + AL_SimplifySpringCompensation (returns Fn_L, Fn_R in N).

    q_fw_legs / tau_fw_legs are in STM32H7 firmware order: [L_phi1, L_phi4, R_phi1, R_phi4].
    Matches `leg->Fn - thrust_comp` in `rl_ctrl_chassis.c` (firmware ground threshold: 50 N).
    """
    q_phi1 = np.array([q_fw_legs[0], q_fw_legs[2]], dtype=np.float64)
    q_phi4 = np.array([q_fw_legs[1], q_fw_legs[3]], dtype=np.float64)
    t_phi1 = np.array([tau_fw_legs[0], tau_fw_legs[2]], dtype=np.float64)
    t_phi4 = np.array([tau_fw_legs[1], tau_fw_legs[3]], dtype=np.float64)
    phi1 = wrap_pi_np(PHI1_OFFSET_RAD + q_phi1)
    phi4 = wrap_pi_np(PHI4_OFFSET_RAD + q_phi4)
    xb = L1_LEN * np.cos(phi1)
    yb = L1_LEN * np.sin(phi1)
    xd = L1_LEN * np.cos(phi4)
    yd = L1_LEN * np.sin(phi4)
    a0 = 2.0 * L2_LEN * (xd - xb)
    b0 = 2.0 * L2_LEN * (yd - yb)
    c0 = (xd - xb) ** 2 + (yd - yb) ** 2
    disc = np.maximum(a0 * a0 + b0 * b0 - c0 * c0, 0.0)
    phi2 = 2.0 * np.arctan2(b0 + np.sqrt(disc), a0 + c0)
    xc = xb + L2_LEN * np.cos(phi2)
    yc = yb + L2_LEN * np.sin(phi2)
    phi3 = np.arctan2(yc - yd, xc - xd)
    l0, _, theta, _, jaco = vmc_from_fw_angles_np(q_phi1, q_phi4, pitch_rad)

    out = []
    for side in range(2):
        j0, j1, j2, j3 = jaco[side]
        det = j0 * j3 - j1 * j2
        if abs(det) < 1e-6:
            det = 1e-6 if det >= 0.0 else -1e-6
        inv0, inv1, inv2, inv3 = j3 / det, -j1 / det, -j2 / det, j0 / det
        f0 = t_phi1[side] * inv0 + t_phi4[side] * inv1
        tp = t_phi1[side] * inv2 + t_phi4[side] * inv3
        fn_motor = f0 * math.cos(float(theta[side])) + tp * math.sin(float(theta[side])) / max(float(l0[side]), 0.05)

        # Exact mirror of 2027 simplify_spring.c:GetCompensation()
        alpha_s = abs(float(wrap_pi_np(phi3[side] - phi4[side] - math.pi)))
        sin_a = math.sin(alpha_s)
        x = SPRING_LENGTH1 - SPRING_LENGTH2 * math.cos(alpha_s) - SPRING_LENGTH3 * math.cos(SPRING_BETA_RAD)
        y = SPRING_LENGTH2 * sin_a - SPRING_LENGTH3 * math.sin(SPRING_BETA_RAD)
        spring_len = math.hypot(x, y)
        if spring_len > 1e-6 and sin_a > 1e-6:
            r = math.sqrt(max(SPRING_LENGTH1 ** 2 + L2_LEN ** 2 - 2.0 * SPRING_LENGTH1 * L2_LEN * math.cos(alpha_s), 0.0))
            comp = (
                spring_force_n * r * SPRING_LENGTH2
                * (SPRING_LENGTH1 * sin_a - SPRING_LENGTH3 * math.sin(alpha_s + SPRING_BETA_RAD))
                / (spring_len * SPRING_LENGTH1 * L2_LEN * sin_a)
            )
        else:
            comp = 0.0
        out.append(float(fn_motor + comp))
    return out[0], out[1]


def project_unified_leg_targets_np(
    q_target_u: np.ndarray,
    pitch_rad: float,
    spec: StepUpDecoderSpec,
) -> np.ndarray:
    """Project unified sim leg targets [4] into interference-free L0 and |theta_target| <= max_theta."""
    q_u = np.asarray(q_target_u, dtype=np.float64).reshape(4)
    zeros = np.asarray(spec.leg_zero_offset_pol, dtype=np.float64)
    q_fw = wrap_pi_np(zeros + q_u)
    phi1 = wrap_pi_np(PHI1_OFFSET_RAD + q_fw[0:2])
    phi4 = wrap_pi_np(PHI4_OFFSET_RAD + q_fw[2:4])

    alpha = 0.5 * wrap_pi_np(phi1 - phi4)
    phi0 = wrap_pi_np(phi4 + alpha)
    swing = wrap_pi_np(phi0 - 0.5 * math.pi)

    alpha_safe = np.clip(alpha, spec.alpha_min, spec.alpha_max)
    max_th = spec.max_target_theta_rad
    sw_lo = max(-max_th, -max_th - float(pitch_rad))
    sw_hi = min(max_th, max_th - float(pitch_rad))
    if sw_lo > sw_hi:
        mid = max(-max_th, min(max_th, -float(pitch_rad)))
        sw_lo = sw_hi = mid
    swing_safe = np.clip(swing, sw_lo, sw_hi)

    phi0_safe = 0.5 * math.pi + swing_safe
    phi1_safe = wrap_pi_np(phi0_safe + alpha_safe)
    phi4_safe = wrap_pi_np(phi0_safe - alpha_safe)

    q_fw_hip = wrap_pi_np(phi1_safe - PHI1_OFFSET_RAD)
    q_fw_hk = wrap_pi_np(phi4_safe - PHI4_OFFSET_RAD)
    q_u_hip = wrap_pi_np(q_fw_hip - zeros[0:2])
    q_u_hk = wrap_pi_np(q_fw_hk - zeros[2:4])
    return np.concatenate((q_u_hip, q_u_hk))


def decode_step_up_leg_targets_np(
    actions_leg: np.ndarray,
    nominal_u: np.ndarray,
    bias_u: np.ndarray,
    pitch_rad: float,
    spec: StepUpDecoderSpec,
    *,
    prev_target_u: np.ndarray | None = None,
    dt: float = 0.02,
) -> np.ndarray:
    """Decode policy leg actions [4] -> safe unified sim targets [4] (NumPy mirror of torch decoder)."""
    act = np.asarray(actions_leg, dtype=np.float64).reshape(4)
    nom = np.asarray(nominal_u, dtype=np.float64).reshape(4)
    bias = np.asarray(bias_u, dtype=np.float64).reshape(4)

    scaled = act * spec.leg_action_scale
    hip_off = np.clip(scaled[0:2], spec.hip_offset_bounds[0], spec.hip_offset_bounds[1])
    hk_off = np.clip(scaled[2:4], spec.hipknee_offset_bounds[0], spec.hipknee_offset_bounds[1])
    raw_target = nom + np.concatenate((hip_off, hk_off)) + bias
    safe_target = project_unified_leg_targets_np(raw_target, pitch_rad, spec)

    if prev_target_u is not None and spec.max_target_rate_rad_s > 0.0 and dt > 0.0:
        prev = np.asarray(prev_target_u, dtype=np.float64).reshape(4)
        max_step = spec.max_target_rate_rad_s * dt
        delta = np.clip(wrap_pi_np(safe_target - prev), -max_step, max_step)
        safe_target = project_unified_leg_targets_np(prev + delta, pitch_rad, spec)
    return safe_target


def invert_step_up_leg_actions_np(
    q_sim_u: np.ndarray,
    nominal_u: np.ndarray,
    bias_u: np.ndarray,
    spec: StepUpDecoderSpec,
) -> np.ndarray:
    """Invert current unified leg pose into equivalent normalized leg actions [4] for smooth handover."""
    q_u = np.asarray(q_sim_u, dtype=np.float64).reshape(4)
    nom = np.asarray(nominal_u, dtype=np.float64).reshape(4)
    bias = np.asarray(bias_u, dtype=np.float64).reshape(4)
    offsets = wrap_pi_np(q_u - nom - bias)
    hip_off = np.clip(offsets[0:2], spec.hip_offset_bounds[0], spec.hip_offset_bounds[1])
    hk_off = np.clip(offsets[2:4], spec.hipknee_offset_bounds[0], spec.hipknee_offset_bounds[1])
    scale = max(spec.leg_action_scale, 1e-6)
    return np.clip(np.concatenate((hip_off, hk_off)) / scale, -10.0, 10.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Vectorized PyTorch VMC Kinematics and Decoder (GPU/CPU, mirror-equivariant)
# ---------------------------------------------------------------------------
def wrap_pi_torch(angle):
    import torch

    return angle - (2.0 * math.pi) * torch.round(angle / (2.0 * math.pi))


def vmc_from_unified_legs_torch(
    q_sim_u,
    pitch_rad,
    leg_zero_offset_pol: tuple[float, float, float, float] = DEFAULT_LEG_ZERO_OFFSET_POL,
):
    """Exact vectorized 2027 VMC from unified sim angles [N, 4] and pitch [N]. Returns (L0, swing, theta, height)."""
    import torch

    zeros = q_sim_u.new_tensor(leg_zero_offset_pol)
    q_fw = wrap_pi_torch(zeros[None, :] + q_sim_u)
    phi1 = wrap_pi_torch(PHI1_OFFSET_RAD + q_fw[:, 0:2])
    phi4 = wrap_pi_torch(PHI4_OFFSET_RAD + q_fw[:, 2:4])
    xb = L1_LEN * torch.cos(phi1)
    yb = L1_LEN * torch.sin(phi1)
    xd = L1_LEN * torch.cos(phi4)
    yd = L1_LEN * torch.sin(phi4)
    a0 = 2.0 * L2_LEN * (xd - xb)
    b0 = 2.0 * L2_LEN * (yd - yb)
    c0 = (xd - xb).square() + (yd - yb).square()
    disc = (a0.square() + b0.square() - c0.square()).clamp_min(0.0)
    phi2 = 2.0 * torch.atan2(b0 + torch.sqrt(disc), a0 + c0)
    xc = xb + L2_LEN * torch.cos(phi2)
    yc = yb + L2_LEN * torch.sin(phi2)
    phi0 = torch.atan2(yc, xc)
    l0 = torch.hypot(xc, yc)
    swing = wrap_pi_torch(phi0 - 0.5 * math.pi)
    theta = wrap_pi_torch(swing + pitch_rad[:, None])
    height = l0 * torch.cos(theta)
    return l0, swing, theta, height


def project_unified_leg_targets_torch(q_target_u, pitch_rad, spec: StepUpDecoderSpec):
    """Vectorized closed-chain projection matching project_unified_leg_targets_np bit-for-bit."""
    import torch

    zeros = q_target_u.new_tensor(spec.leg_zero_offset_pol)
    q_fw = wrap_pi_torch(zeros[None, :] + q_target_u)
    phi1 = wrap_pi_torch(PHI1_OFFSET_RAD + q_fw[:, 0:2])
    phi4 = wrap_pi_torch(PHI4_OFFSET_RAD + q_fw[:, 2:4])

    alpha = 0.5 * wrap_pi_torch(phi1 - phi4)
    phi0 = wrap_pi_torch(phi4 + alpha)
    swing = wrap_pi_torch(phi0 - 0.5 * math.pi)

    alpha_safe = alpha.clamp(spec.alpha_min, spec.alpha_max)
    max_th = spec.max_target_theta_rad
    sw_lo = torch.maximum(pitch_rad.new_full(pitch_rad.shape, -max_th), -max_th - pitch_rad)
    sw_hi = torch.minimum(pitch_rad.new_full(pitch_rad.shape, max_th), max_th - pitch_rad)
    collapsed = sw_lo > sw_hi
    mid = (-pitch_rad).clamp(-max_th, max_th)
    sw_lo = torch.where(collapsed, mid, sw_lo)[:, None]
    sw_hi = torch.where(collapsed, mid, sw_hi)[:, None]
    swing_safe = torch.minimum(torch.maximum(swing, sw_lo), sw_hi)

    phi0_safe = 0.5 * math.pi + swing_safe
    phi1_safe = wrap_pi_torch(phi0_safe + alpha_safe)
    phi4_safe = wrap_pi_torch(phi0_safe - alpha_safe)

    q_fw_hip = wrap_pi_torch(phi1_safe - PHI1_OFFSET_RAD)
    q_fw_hk = wrap_pi_torch(phi4_safe - PHI4_OFFSET_RAD)
    q_u_hip = wrap_pi_torch(q_fw_hip - zeros[None, 0:2])
    q_u_hk = wrap_pi_torch(q_fw_hk - zeros[None, 2:4])
    return torch.cat((q_u_hip, q_u_hk), dim=1)


def decode_step_up_leg_targets_torch(
    actions_leg,
    nominal_u,
    bias_u,
    pitch_rad,
    spec: StepUpDecoderSpec,
    *,
    prev_target_u=None,
    dt: float = 0.02,
):
    """Vectorized Stage 05 leg decoder [N, 4] matching decode_step_up_leg_targets_np."""
    import torch

    scaled = actions_leg * spec.leg_action_scale
    hip_off = scaled[:, 0:2].clamp(spec.hip_offset_bounds[0], spec.hip_offset_bounds[1])
    hk_off = scaled[:, 2:4].clamp(spec.hipknee_offset_bounds[0], spec.hipknee_offset_bounds[1])
    raw_target = nominal_u + torch.cat((hip_off, hk_off), dim=1) + bias_u
    safe_target = project_unified_leg_targets_torch(raw_target, pitch_rad, spec)

    if prev_target_u is not None and spec.max_target_rate_rad_s > 0.0 and dt > 0.0:
        max_step = spec.max_target_rate_rad_s * dt
        delta = wrap_pi_torch(safe_target - prev_target_u).clamp(-max_step, max_step)
        safe_target = project_unified_leg_targets_torch(prev_target_u + delta, pitch_rad, spec)
    return safe_target
