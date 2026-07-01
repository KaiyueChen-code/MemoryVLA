"""Shared schema constants for the VB-VLA bimanual MemoryVLA port."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryVLABimanualSchema:
    image_left_key: str = "observation.images.camera0"
    image_right_key: str = "observation.images.camera1"
    image_stitched_key: str = "observation.images.stitched"
    state_key: str = "observation.state"
    action_key: str = "actions"
    task_key: str = "task"
    timestamp_key: str = "timestamp"
    action_frame: str = "per_arm_local_quest"
    action_layout: str = "left_xyz_rot6d_grip__right_xyz_rot6d_grip"
    state_dim: int = 20
    action_dim: int = 20


SCHEMA = MemoryVLABimanualSchema()
