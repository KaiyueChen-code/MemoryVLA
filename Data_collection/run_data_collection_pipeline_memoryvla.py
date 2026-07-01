#!/usr/bin/env python3
"""One-click VB raw data -> MemoryVLA bimanual 20D dataset pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

work_dir = Path(__file__).parent.absolute()
project_root = work_dir.parent
sys.path.insert(0, str(project_root / "policy" / "src"))

from openpi.training.config import DATA_CONVERT_CONFIG  # noqa: E402


def build_cmd_for_step(step_name: str, step_path: Path, cfg) -> list[str]:
    if step_name == "01_crop_img.py":
        return [
            sys.executable,
            str(step_path),
            "--task_name",
            cfg.task_name,
            "--task_type",
            cfg.task_type,
            "--single_hand_side",
            cfg.single_hand_side,
            "--visual_out_res",
            str(cfg.visual_out_res[0]),
            str(cfg.visual_out_res[1]),
            "--tactile_out_res",
            str(cfg.tactile_out_res[0]),
            str(cfg.tactile_out_res[1]),
        ]

    if step_name == "04_get_aruco_pos.py":
        marker_size_map_json = json.dumps({str(k): v for k, v in cfg.marker_size_map.items()})
        return [
            sys.executable,
            str(step_path),
            "--task_name",
            cfg.task_name,
            "--task_type",
            cfg.task_type,
            "--single_hand_side",
            cfg.single_hand_side,
            "--cam_intrinsic_json_path",
            cfg.cam_intrinsic_json_path,
            "--aruco_dict",
            cfg.aruco_dict,
            "--marker_size_map",
            marker_size_map_json,
            "--max_workers",
            str(cfg.aruco_max_workers),
        ]

    if step_name == "05_get_width.py":
        return [
            sys.executable,
            str(step_path),
            "--task_name",
            cfg.task_name,
            "--task_type",
            cfg.task_type,
            "--single_hand_side",
            cfg.single_hand_side,
            "--left_aruco_left_id",
            str(cfg.left_aruco_left_id),
            "--left_aruco_right_id",
            str(cfg.left_aruco_right_id),
            "--right_aruco_left_id",
            str(cfg.right_aruco_left_id),
            "--right_aruco_right_id",
            str(cfg.right_aruco_right_id),
        ]

    if step_name == "07_generate_dataset_plan.py":
        cmd = [
            sys.executable,
            str(step_path),
            "--task_name",
            cfg.task_name,
            "--min_episode_length",
            str(cfg.min_episode_length),
            "--visual_cam_latency",
            str(cfg.visual_cam_latency),
            "--pose_latency",
            str(cfg.pose_latency),
        ]
        if cfg.use_tactile_img:
            cmd.append("--use_tactile_img")
        return cmd

    if step_name == "convert_raw_to_memoryvla_bimanual_rlds.py":
        output_root = getattr(cfg, "memoryvla_output_root", None)
        if output_root is None:
            output_root = str(project_root / "datasets" / "memoryvla")
        cmd = [
            sys.executable,
            str(step_path),
            "--task_name",
            cfg.task_name,
            "--output_root",
            str(output_root),
            "--fps",
            str(cfg.fps),
            "--smooth_sigma",
            str(cfg.smooth_sigma),
            "--tag_scale",
            str(cfg.tag_scale),
            "--episode_begin",
            str(cfg.episode_begin),
            "--visual_out_res",
            str(cfg.visual_out_res[0]),
            str(cfg.visual_out_res[1]),
            "--tactile_out_res",
            str(cfg.tactile_out_res[0]),
            str(cfg.tactile_out_res[1]),
            "--language_instruction",
            *cfg.language_instruction,
        ]
        if cfg.episode_end is not None:
            cmd.extend(["--episode_end", str(cfg.episode_end)])
        cmd.append("--overwrite" if getattr(cfg, "memoryvla_overwrite", getattr(cfg, "lerobot_overwrite", False)) else "--no-overwrite")
        cmd.append("--use_tactile_img" if cfg.use_tactile_img else "--no-use_tactile_img")
        cmd.append("--use_mask" if cfg.use_mask else "--no-use_mask")
        cmd.append("--use_inpaint_tag" if cfg.use_inpaint_tag else "--no-use_inpaint_tag")
        if getattr(cfg, "memoryvla_stitched_image", False):
            cmd.append("--stitched_image")
        if cfg.fisheye_mask_center is not None:
            cmd.extend(["--fisheye_center", str(cfg.fisheye_mask_center[0]), str(cfg.fisheye_mask_center[1])])
        cmd.extend(
            [
                "--fisheye_radius",
                str(cfg.fisheye_mask_radius),
                "--fisheye_fill_color",
                str(cfg.fisheye_mask_fill_color[0]),
                str(cfg.fisheye_mask_fill_color[1]),
                str(cfg.fisheye_mask_fill_color[2]),
            ]
        )
        return cmd

    raise ValueError(f"Unknown step: {step_name}")


def run_pipeline() -> bool:
    cfg = DATA_CONVERT_CONFIG
    pipeline_dir = work_dir / "vitamin_b_data_collection_pipeline"
    if cfg.task_type != "bimanual" or cfg.single_arm:
        print("[ERROR] MemoryVLA bimanual 20D export requires task_type=bimanual and single_arm=False.")
        return False
    if getattr(cfg, "state_dim", 20) != 20 or getattr(cfg, "action_dim", 20) != 20:
        print("[ERROR] MemoryVLA bimanual 20D export requires state_dim=20 and action_dim=20.")
        return False

    output_root = getattr(cfg, "memoryvla_output_root", None) or str(project_root / "datasets" / "memoryvla")
    print("MemoryVLA pipeline config:")
    print(f"  task_name      : {cfg.task_name}")
    print(f"  task_type      : {cfg.task_type}")
    print(f"  state/action   : {getattr(cfg, 'state_dim', None)} / {getattr(cfg, 'action_dim', None)}")
    print(f"  visual_out_res : {cfg.visual_out_res}")
    print(f"  use_tactile_img: {cfg.use_tactile_img}")
    print(f"  output_root    : {output_root}")
    print(f"  output_dataset : {Path(output_root) / 'custom_finetuning' / '1.0.0'}")
    input("\nPress Enter to continue...")

    pipeline_steps = [
        "04_get_aruco_pos.py",
        "01_crop_img.py",
        "05_get_width.py",
        "07_generate_dataset_plan.py",
        ("convert_raw_to_memoryvla_bimanual_rlds.py", "policy"),
    ]

    for step in pipeline_steps:
        if isinstance(step, tuple):
            step_name, subdir = step
            step_path = project_root / subdir / "scripts" / step_name
        else:
            step_name = step
            step_path = pipeline_dir / step

        print(f"\n{'=' * 50}")
        print(f"Running step: {step_name}")
        print(f"{'=' * 50}\n")

        env = os.environ.copy()
        env["PYTHONPATH"] = (
            str(project_root / "policy" / "src")
            + os.pathsep
            + str(project_root)
            + os.pathsep
            + str(work_dir)
            + os.pathsep
            + env.get("PYTHONPATH", "")
        )
        cmd = build_cmd_for_step(step_name, step_path, cfg)
        print(f"Executing: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True, cwd=str(project_root), env=env)
        except subprocess.CalledProcessError as exc:
            print(f"Error running step {step_name}: exit code {exc.returncode}")
            return False

    print("\nMemoryVLA pipeline completed successfully!")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if run_pipeline() else 1)
