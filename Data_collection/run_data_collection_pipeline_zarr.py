import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

work_dir = Path(__file__).parent.absolute()
print(work_dir)
sys.path.append(str(work_dir))
os.chdir(work_dir)
print(f"Working directory: {work_dir}")

project_root = work_dir.parent  # VB-VLA 根目录

sys.path.insert(0, str(project_root / "policy" / "src"))
from openpi.training.config import DATA_CONVERT_CONFIG


def build_cmd_for_step(step_name: str, step_path: Path, cfg) -> list:
    """与 run_data_collection_pipeline_le.py 一致：01 / 04 / 05 / 07 使用 DataConvertConfig。"""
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

    raise ValueError(f"Unknown step for build_cmd_for_step: {step_name}")


def run_pipeline(yaml_for_step08: Path) -> bool:
    cfg = DATA_CONVERT_CONFIG
    pipeline_dir = work_dir / "vitamin_b_data_collection_pipeline"

    yaml_for_step08 = yaml_for_step08.resolve()

    print("Zarr pipeline: steps 01/04/05/07 use policy/src/openpi/training/config.py → DATA_CONVERT_CONFIG")
    print(f"Step 08 uses YAML only: {yaml_for_step08}")
    print("Ensure task.name in that YAML matches DATA_CONVERT_CONFIG.task_name for 08 I/O paths.")
    print()
    print("Pipeline config (from DATA_CONVERT_CONFIG):")
    print(f"  task_name       : {cfg.task_name}")
    print(f"  task_type       : {cfg.task_type}")
    print(f"  use_tactile_img : {cfg.use_tactile_img}")
    print(f"  visual_out_res  : {cfg.visual_out_res}")
    input("\nPress Enter to continue...")

    pipeline_steps = [
        #"01_crop_img.py",
        #"04_get_aruco_pos.py",
        #"05_get_width.py",
        #"07_generate_dataset_plan.py",
        "08_generate_replay_buffer.py",
    ]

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

    for step_name in pipeline_steps:
        step_path = pipeline_dir / step_name
        print(f"\n{'=' * 50}")
        print(f"Running step: {step_name}")
        print(f"{'=' * 50}\n")

        if step_name == "08_generate_replay_buffer.py":
            cmd = [sys.executable, str(step_path), "--cfg", str(yaml_for_step08)]
        else:
            cmd = build_cmd_for_step(step_name, step_path, cfg)

        print(f"Executing: {' '.join(cmd)}")

        try:
            subprocess.run(cmd, check=True, cwd=str(project_root), env=env)
        except subprocess.CalledProcessError as e:
            print(f"Error running {step_name}:")
            print(f"Exit code: {e.returncode}")
            print("\nPipeline failed. Stopping execution.")
            return False

        print(f"\nCompleted step: {step_name}\n")

    print("\nPipeline completed successfully!")
    return True


if __name__ == "__main__":
    default_yaml = work_dir / "config" / "VB_task_config.yaml"
    parser = argparse.ArgumentParser(
        description="Zarr replay-buffer pipeline: 01/04/05/07 from DATA_CONVERT_CONFIG; 08 from YAML."
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default=str(default_yaml),
        help="YAML path for 08_generate_replay_buffer.py only (default: config/VB_task_config.yaml under Data_collection)",
    )
    args = parser.parse_args()
    run_pipeline(Path(args.cfg))
