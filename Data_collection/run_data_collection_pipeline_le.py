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

# 从 config.py 中读取所有参数（单一配置入口）
sys.path.insert(0, str(project_root / "policy" / "src"))
from openpi.training.config import DATA_CONVERT_CONFIG


def build_cmd_for_step(step_name, step_path, cfg):
    """为每个 pipeline 步骤构建 CLI 命令，参数全部来自 DataConvertConfig。"""
    if step_name == "01_crop_img.py":
        return [
            sys.executable, str(step_path),
            "--task_name", cfg.task_name,
            "--task_type", cfg.task_type,
            "--single_hand_side", cfg.single_hand_side,
            "--visual_out_res", str(cfg.visual_out_res[0]), str(cfg.visual_out_res[1]),
            "--tactile_out_res", str(cfg.tactile_out_res[0]), str(cfg.tactile_out_res[1]),
        ]

    elif step_name == "04_get_aruco_pos.py":
        marker_size_map_json = json.dumps(
            {str(k): v for k, v in cfg.marker_size_map.items()}
        )
        return [
            sys.executable, str(step_path),
            "--task_name", cfg.task_name,
            "--task_type", cfg.task_type,
            "--single_hand_side", cfg.single_hand_side,
            "--cam_intrinsic_json_path", cfg.cam_intrinsic_json_path,
            "--aruco_dict", cfg.aruco_dict,
            "--marker_size_map", marker_size_map_json,
            "--max_workers", str(cfg.aruco_max_workers),
        ]

    elif step_name == "05_get_width.py":
        return [
            sys.executable, str(step_path),
            "--task_name", cfg.task_name,
            "--task_type", cfg.task_type,
            "--single_hand_side", cfg.single_hand_side,
            "--left_aruco_left_id", str(cfg.left_aruco_left_id),
            "--left_aruco_right_id", str(cfg.left_aruco_right_id),
            "--right_aruco_left_id", str(cfg.right_aruco_left_id),
            "--right_aruco_right_id", str(cfg.right_aruco_right_id),
        ]

    elif step_name == "07_generate_dataset_plan.py":
        cmd = [
            sys.executable, str(step_path),
            "--task_name", cfg.task_name,
            "--min_episode_length", str(cfg.min_episode_length),
            "--visual_cam_latency", str(cfg.visual_cam_latency),
            "--pose_latency", str(cfg.pose_latency),
        ]
        if cfg.use_tactile_img:
            cmd.append("--use_tactile_img")
        return cmd

    elif step_name == "convert_raw_to_lerobot_smooth.py":
        cmd = [
            sys.executable, str(step_path),
            "--task_name", cfg.task_name,
            "--fps", str(cfg.fps),
            "--smooth_sigma", str(cfg.smooth_sigma),
            "--tag_scale", str(cfg.tag_scale),
            "--lerobot-jpeg-quality", str(getattr(cfg, "lerobot_jpeg_quality", 94)),
            "--chunk_size", str(getattr(cfg, "lerobot_chunk_size", 30)),
            "--episode_begin", str(cfg.episode_begin),
            "--image_writer_threads", str(cfg.image_writer_threads),
            "--image_writer_processes", str(cfg.image_writer_processes),
            "--language_instruction", *cfg.language_instruction,
        ]
        if cfg.episode_end is not None:
            cmd.extend(["--episode_end", str(cfg.episode_end)])
        if cfg.output_repo_id:
            cmd.extend(["--output_repo_id", cfg.output_repo_id])
        if getattr(cfg, "lerobot_overwrite", False):
            cmd.append("--overwrite")
        else:
            cmd.append("--no-overwrite")
        if cfg.single_arm:
            cmd.append("--single_arm")
        else:
            cmd.append("--no-single_arm")
        if cfg.no_state:
            cmd.append("--no_state")
        else:
            cmd.append("--no-no_state")
        if cfg.use_tactile_img:
            cmd.append("--use_tactile_img")
        else:
            cmd.append("--no-use_tactile_img")
        if cfg.use_inpaint_tag:
            cmd.append("--use_inpaint_tag")
        else:
            cmd.append("--no-use_inpaint_tag")
        if getattr(cfg, "state_dim", None) is not None:
            cmd.extend(["--state_dim", str(cfg.state_dim)])
        if getattr(cfg, "action_dim", None) is not None:
            cmd.extend(["--action_dim", str(cfg.action_dim)])
        if cfg.use_mask:
            cmd.extend(
                [
                    "--use_mask",
                    "--fisheye_radius", str(cfg.fisheye_mask_radius),
                    "--fisheye_fill_color",
                    str(cfg.fisheye_mask_fill_color[0]),
                    str(cfg.fisheye_mask_fill_color[1]),
                    str(cfg.fisheye_mask_fill_color[2]),
                ]
            )
            if cfg.fisheye_mask_center is not None:
                cmd.extend(
                    [
                        "--fisheye_center",
                        str(cfg.fisheye_mask_center[0]),
                        str(cfg.fisheye_mask_center[1]),
                    ]
                )
        else:
            cmd.append("--no-use_mask")
        return cmd

    raise ValueError(f"Unknown step: {step_name}")


def run_pipeline():
    cfg = DATA_CONVERT_CONFIG
    pipeline_dir = work_dir / "vitamin_b_data_collection_pipeline"

    # Raw recording uses cfg.camera_path_left_hand/right_hand (see 00_get_data.py).
    # If you just changed USB ports, make sure udev symlinks exist to avoid /dev/videoX port jump.
    left_cam = getattr(cfg, "camera_path_left_hand", None)
    right_cam = getattr(cfg, "camera_path_right_hand", None)
    if left_cam == "/dev/cam_left" or right_cam == "/dev/cam_right":
        # This pipeline itself doesn't capture raw camera frames, but the warning helps avoid later failures.
        if not (Path("/dev/cam_left").exists() and Path("/dev/cam_right").exists()):
            print(
                "\n[WARN] /dev/cam_left or /dev/cam_right symlink not found.\n"
                "       If you changed camera USB ports, run:\n"
                "         bash Data_collection/setup_hbvcam_udev.sh\n"
                "       (optionally with --left-id/--right-id) and replug cameras once.\n"
            )

    if cfg.task_type == "bimanual" and cfg.single_arm:
        print(
            "[ERROR] task_type=bimanual 与 single_arm=True 冲突：convert 会强制成单机械臂、"
            "state_dim/action_dim 会变成 7/10。请在 config.py 里设 single_arm=False，"
            "并按需设置 state_dim / action_dim（双臂常为 20/20）。\n"
        )
        return False

    print("Pipeline config:")
    print(f"  task_name      : {cfg.task_name}")
    print(f"  task_type      : {cfg.task_type}")
    print(f"  single_arm     : {cfg.single_arm}")
    print(f"  state_dim      : {getattr(cfg, 'state_dim', None)}")
    print(f"  action_dim     : {getattr(cfg, 'action_dim', None)}")
    print(f"  visual_out_res : {cfg.visual_out_res}")
    print(f"  use_tactile_img: {cfg.use_tactile_img}")
    print(f"  use_mask       : {cfg.use_mask}")
    print(f"  use_inpaint_tag: {cfg.use_inpaint_tag}")
    print(f"  fps            : {cfg.fps}")
    print(f"  no_state       : {cfg.no_state}")
    print(f"  episode_begin / episode_end: {cfg.episode_begin} / {cfg.episode_end}")
    print(f"  lerobot_chunk_size   : {getattr(cfg, 'lerobot_chunk_size', 30)}")
    print(f"  lerobot_overwrite    : {getattr(cfg, 'lerobot_overwrite', False)}")
    print(f"  lerobot_jpeg_quality : {getattr(cfg, 'lerobot_jpeg_quality', 94)} (0=PNG, 1–100=JPEG)")
    print(f"  image_writer_threads / processes: {cfg.image_writer_threads} / {cfg.image_writer_processes}")
    print(f"  visual_out_res / tactile_out_res: {cfg.visual_out_res} / {cfg.tactile_out_res}")
    print(f"  hf_lerobot_home: {getattr(cfg, 'hf_lerobot_home', None)}  (→ HF_LEROBOT_HOME)")
    print(f"  output_repo_id : {cfg.output_repo_id}  (None 时由 convert 按规则默认)")
    input("\nPress Enter to continue...")

    pipeline_steps = [
        "04_get_aruco_pos.py",
        "01_crop_img.py",
        "05_get_width.py",
        "07_generate_dataset_plan.py",
        ("convert_raw_to_lerobot_smooth.py", "policy"),
    ]

    for step in pipeline_steps:
        if isinstance(step, tuple):
            step_name, subdir = step
            step_path = project_root / subdir / "scripts" / step_name
        else:
            step_name = step
            step_path = pipeline_dir / step

        print(f"\n{'='*50}")
        print(f"Running step: {step_name}")
        print(f"{'='*50}\n")

        env = os.environ.copy()
        env["PYTHONPATH"] = (
            str(project_root / "policy" / "src")
            + os.pathsep + str(project_root)
            + os.pathsep + str(work_dir)
            + os.pathsep + env.get("PYTHONPATH", "")
        )
        hf_lh = getattr(cfg, "hf_lerobot_home", None)
        if hf_lh:
            env["HF_LEROBOT_HOME"] = str(Path(hf_lh).expanduser())

        cmd = build_cmd_for_step(step_name, step_path, cfg)
        print(f"Executing: {' '.join(cmd)}")

        try:
            subprocess.run(cmd, check=True, cwd=str(project_root), env=env)
        except subprocess.CalledProcessError as e:
            print(f"Error running step {step_name}:")
            print(f"Exit code: {e.returncode}")
            print("\nPipeline failed. Stopping execution.")
            return False

        print(f"\nCompleted step: {step_name}\n")

    print("\nPipeline completed successfully!")
    return True


if __name__ == "__main__":
    run_pipeline()