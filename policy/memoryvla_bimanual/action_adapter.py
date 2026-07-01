"""Action conversions for VB-VLA bimanual MemoryVLA reproduction.

VB-VLA currently trains bimanual policies with 20D actions:
    left  = delta xyz + rotation 6D columns + gripper
    right = delta xyz + rotation 6D columns + gripper

MemoryVLA's public custom-data interface is based on 7D EEF actions. For
bimanual use we extend it to 14D:
    left  = delta xyz + delta rpy + gripper
    right = delta xyz + delta rpy + gripper
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from policy.common.pose_repr_util import convert_pose_mat_rep
from utils.pose_util import mat_to_pose, pose10d_to_pose_col, pose_to_mat


@dataclass(frozen=True)
class BimanualActionLayout:
    """Canonical dimensions for VB-VLA bimanual MemoryVLA actions."""

    num_arms: int = 2
    vb_arm_dim: int = 10
    memoryvla_arm_dim: int = 7
    env_arm_dim: int = 7

    @property
    def vb_dim(self) -> int:
        return self.num_arms * self.vb_arm_dim

    @property
    def memoryvla_dim(self) -> int:
        return self.num_arms * self.memoryvla_arm_dim

    @property
    def env_dim(self) -> int:
        return self.num_arms * self.env_arm_dim


DEFAULT_LAYOUT = BimanualActionLayout()


def _as_action_chunk(action: np.ndarray, action_dim: int, name: str) -> tuple[np.ndarray, bool]:
    arr = np.asarray(action, dtype=np.float32)
    squeeze = False
    if arr.ndim == 1:
        arr = arr[None, :]
        squeeze = True
    if arr.ndim != 2 or arr.shape[-1] != action_dim:
        raise ValueError(f"{name} must have shape ({action_dim},) or (T, {action_dim}), got {arr.shape}")
    return arr, squeeze


def vb20_to_memoryvla14(action20: np.ndarray) -> np.ndarray:
    """Convert VB-VLA 20D relative bimanual action chunks to MemoryVLA 14D.

    The resulting 14D action remains in the same per-arm local relative frame.
    Rotation is represented as Euler RPY in xyz convention.
    """

    action20, squeeze = _as_action_chunk(action20, DEFAULT_LAYOUT.vb_dim, "action20")
    output = np.zeros((action20.shape[0], DEFAULT_LAYOUT.memoryvla_dim), dtype=np.float32)

    for arm_idx in range(DEFAULT_LAYOUT.num_arms):
        vb_start = arm_idx * DEFAULT_LAYOUT.vb_arm_dim
        mv_start = arm_idx * DEFAULT_LAYOUT.memoryvla_arm_dim

        pose10 = action20[:, vb_start : vb_start + 9]
        grip = action20[:, vb_start + 9 : vb_start + 10]
        pose_mat = pose10d_to_pose_col(pose10)
        xyz = pose_mat[:, :3, 3]
        rpy = Rotation.from_matrix(pose_mat[:, :3, :3]).as_euler("xyz", degrees=False)

        output[:, mv_start : mv_start + 3] = xyz
        output[:, mv_start + 3 : mv_start + 6] = rpy.astype(np.float32)
        output[:, mv_start + 6 : mv_start + 7] = grip

    return output[0] if squeeze else output


def memoryvla14_to_env_absolute(
    action14: np.ndarray,
    env_obs: Mapping[str, np.ndarray],
    action_pose_repr: str = "relative",
) -> np.ndarray:
    """Convert MemoryVLA 14D local deltas to BimanualUmiEnv absolute commands.

    `BimanualUmiEnv.exec_actions` expects:
        [left absolute quest pose6, left gripper,
         right absolute quest pose6, right gripper]
    """

    action14, squeeze = _as_action_chunk(action14, DEFAULT_LAYOUT.memoryvla_dim, "action14")
    env_action_parts: list[np.ndarray] = []

    for arm_idx in range(DEFAULT_LAYOUT.num_arms):
        start = arm_idx * DEFAULT_LAYOUT.memoryvla_arm_dim
        arm_action = action14[:, start : start + DEFAULT_LAYOUT.memoryvla_arm_dim]
        xyz = arm_action[:, :3]
        rpy = arm_action[:, 3:6]
        grip = arm_action[:, 6:7]

        delta_mat = np.tile(np.eye(4, dtype=np.float32), (action14.shape[0], 1, 1))
        delta_mat[:, :3, :3] = Rotation.from_euler("xyz", rpy, degrees=False).as_matrix().astype(np.float32)
        delta_mat[:, :3, 3] = xyz

        curr_pose = np.concatenate(
            [
                np.asarray(env_obs[f"robot{arm_idx}_eef_pos"][-1], dtype=np.float32),
                np.asarray(env_obs[f"robot{arm_idx}_eef_rot_axis_angle"][-1], dtype=np.float32),
            ],
            axis=-1,
        )
        curr_pose_mat = pose_to_mat(curr_pose)
        target_mat = convert_pose_mat_rep(
            pose_mat=delta_mat,
            base_pose_mat=curr_pose_mat,
            pose_rep=action_pose_repr,
            backward=True,
        )
        target_pose = mat_to_pose(target_mat).astype(np.float32)
        env_action_parts.extend([target_pose, grip])

    env_action = np.concatenate(env_action_parts, axis=-1)
    return env_action[0] if squeeze else env_action


def clamp_memoryvla14_delta_action(
    action14: np.ndarray,
    max_delta_xyz: float = 0.02,
    max_delta_rpy: float = 0.25,
    gripper_min: float | None = None,
    gripper_max: float | None = None,
) -> np.ndarray:
    """Apply conservative per-step clamps to a MemoryVLA bimanual action chunk."""

    action14, squeeze = _as_action_chunk(action14, DEFAULT_LAYOUT.memoryvla_dim, "action14")
    clamped = action14.copy()

    for arm_idx in range(DEFAULT_LAYOUT.num_arms):
        start = arm_idx * DEFAULT_LAYOUT.memoryvla_arm_dim
        clamped[:, start : start + 3] = np.clip(
            clamped[:, start : start + 3],
            -float(max_delta_xyz),
            float(max_delta_xyz),
        )
        clamped[:, start + 3 : start + 6] = np.clip(
            clamped[:, start + 3 : start + 6],
            -float(max_delta_rpy),
            float(max_delta_rpy),
        )
        if gripper_min is not None or gripper_max is not None:
            lo = -np.inf if gripper_min is None else float(gripper_min)
            hi = np.inf if gripper_max is None else float(gripper_max)
            clamped[:, start + 6 : start + 7] = np.clip(clamped[:, start + 6 : start + 7], lo, hi)

    return clamped[0] if squeeze else clamped

