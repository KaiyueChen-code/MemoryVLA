#!/usr/bin/env python3
"""
Raw Data -> LeRobot (streaming version).

Compared with convert_raw_to_lerobot_smooth.py, this version avoids:
1) loading all episode images into one large np.stack
2) building a full in-memory list of frames before writing

It reads image files frame-by-frame and writes each frame immediately.
"""

import argparse
import csv
import os
import pickle
import random
import re
import shutil
import sys
import traceback
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from utils.config_utils import get_mandatory_config
from utils.cv_util import draw_fisheye_mask, get_fisheye_image_transform, get_tactile_image_transform, inpaint_tag
from utils.pose_util import mat_to_pose, pose_to_mat

try:
    from openpi.training import config as training_config

    HAS_TRAINING_CONFIG = True
except ImportError:
    HAS_TRAINING_CONFIG = False

_DEFAULT_SINGLE_ARM = False
_DEFAULT_TASK_NAME = None
_DEFAULT_OUTPUT_REPO_ID = None
_DEFAULT_FPS = 30
_DEFAULT_SMOOTH_SIGMA = 1.0
_DEFAULT_NO_STATE = False
_DEFAULT_USE_TACTILE_IMG = True
_DEFAULT_USE_MASK = False
_DEFAULT_USE_INPAINT_TAG = True
_DEFAULT_TAG_SCALE = 1.3
_DEFAULT_STATE_DIM = None
_DEFAULT_ACTION_DIM = None
_DEFAULT_IMAGE_WRITER_THREADS = 1
_DEFAULT_IMAGE_WRITER_PROCESSES = 1
_DEFAULT_EPISODE_BEGIN = 0
_DEFAULT_EPISODE_END = None
_DEFAULT_FISHEYE_RADIUS = 390
_DEFAULT_FISHEYE_CENTER = None
_DEFAULT_FISHEYE_FILL_COLOR = [0, 0, 0]
if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_CONFIG"):
    _dcc = training_config.DATA_CONVERT_CONFIG
    _DEFAULT_SINGLE_ARM = bool(_dcc.single_arm)
    _DEFAULT_TASK_NAME = str(_dcc.task_name)
    _DEFAULT_OUTPUT_REPO_ID = _dcc.output_repo_id
    _DEFAULT_FPS = int(_dcc.fps)
    _DEFAULT_SMOOTH_SIGMA = float(_dcc.smooth_sigma)
    _DEFAULT_NO_STATE = bool(_dcc.no_state)
    _DEFAULT_USE_TACTILE_IMG = bool(_dcc.use_tactile_img)
    _DEFAULT_USE_MASK = bool(_dcc.use_mask)
    _DEFAULT_USE_INPAINT_TAG = bool(_dcc.use_inpaint_tag)
    _DEFAULT_TAG_SCALE = float(_dcc.tag_scale)
    _DEFAULT_STATE_DIM = _dcc.state_dim
    _DEFAULT_ACTION_DIM = _dcc.action_dim
    _DEFAULT_IMAGE_WRITER_THREADS = int(_dcc.image_writer_threads)
    _DEFAULT_IMAGE_WRITER_PROCESSES = int(_dcc.image_writer_processes)
    _DEFAULT_EPISODE_BEGIN = int(_dcc.episode_begin)
    _DEFAULT_EPISODE_END = _dcc.episode_end
    _DEFAULT_FISHEYE_RADIUS = int(_dcc.fisheye_mask_radius)
    _DEFAULT_FISHEYE_CENTER = _dcc.fisheye_mask_center
    _DEFAULT_FISHEYE_FILL_COLOR = list(_dcc.fisheye_mask_fill_color)

IMAGE_KEYS = [
    ("camera0_rgb", "observation.images.camera0"),
    ("camera1_rgb", "observation.images.camera1"),
    ("camera0_left_tactile", "observation.images.tactile_left_0"),
    ("camera0_right_tactile", "observation.images.tactile_right_0"),
    ("camera1_left_tactile", "observation.images.tactile_left_1"),
    ("camera1_right_tactile", "observation.images.tactile_right_1"),
]
SOURCE_TO_FEATURE = dict(IMAGE_KEYS)


def _process_image(img: Optional[np.ndarray], target_h: int = 224, target_w: int = 224) -> np.ndarray:
    if img is None:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.dtype != np.uint8:
        if img.dtype in (np.float32, np.float64):
            img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else np.clip(img, 0, 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    try:
        return cv2.resize(img, (target_w, target_h))
    except Exception:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)


def _smooth_pose_matrices(mats: list[np.ndarray], sigma: float) -> list[np.ndarray]:
    if sigma <= 0 or len(mats) < 3:
        return mats
    mat_arr = np.stack(mats)
    trans = mat_arr[:, :3, 3]
    trans_smooth = gaussian_filter1d(trans, sigma=sigma, axis=0)
    rot = mat_arr[:, :3, :3]
    rot_smooth = gaussian_filter1d(rot, sigma=sigma, axis=0)
    smoothed: list[np.ndarray] = []
    for t in range(len(mats)):
        u, _, vt = np.linalg.svd(rot_smooth[t])
        r = u @ vt
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1
            r = u @ vt
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = r
        m[:3, 3] = trans_smooth[t]
        smoothed.append(m)
    return smoothed


def _load_image_files_from_folder(video_path: Path, hand: str, demo_dir: Path) -> list[Path]:
    csv_file = demo_dir / f"{hand}_hand_timestamps.csv"
    img_files: list[Path] = []
    if csv_file.exists():
        with csv_file.open("r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            if "filename" in fieldnames:
                for row in reader:
                    filename = row.get("filename", "")
                    if not filename:
                        continue
                    p = video_path / filename
                    if p.exists():
                        img_files.append(p)
                    else:
                        p2 = video_path / Path(filename).name
                        if p2.exists():
                            img_files.append(p2)
    if not img_files:
        all_img_files = list(video_path.glob("*.jpg"))
        img_files = sorted(
            all_img_files,
            key=lambda p: int(re.search(r"(\d+)(?=\.jpg$)", p.name).group(1))
            if re.search(r"(\d+)(?=\.jpg$)", p.name)
            else p.name,
        )
    return img_files


def _get_hand_from_usage_name(usage_name: str) -> str:
    if usage_name.startswith("left_hand") or (usage_name.startswith("left_") and "visual" in usage_name):
        return "left"
    if usage_name.startswith("right_hand") or (usage_name.startswith("right_") and "visual" in usage_name):
        return "right"
    if "left" in usage_name.split("_")[:2]:
        return "left"
    if "right" in usage_name.split("_")[:2]:
        return "right"
    return "left"


def _get_hand_position_idx(usage_name: str, task: dict) -> int:
    if "left_hand" in usage_name:
        return 0
    if "right_hand" in usage_name:
        return 1
    if "visual" in usage_name:
        if usage_name in ("visual", "left_visual"):
            return 0
        if usage_name in ("right_hand_visual", "right_visual"):
            return 1
        return task.get("hand_position_idx", 0)
    return task.get("hand_position_idx", 0)


def _resolve_dataset_name(usage_name: str, camera: dict, use_tactile_img: bool) -> Optional[str]:
    hand_position_idx = _get_hand_position_idx(usage_name, camera)
    if "visual" in usage_name:
        return SOURCE_TO_FEATURE.get(f"camera{hand_position_idx}_rgb")
    if "tactile" in usage_name:
        if not use_tactile_img:
            return None
        parts = usage_name.split("_")
        if len(parts) >= 4 and parts[1] == "hand" and parts[3] == "tactile":
            sensor_side = parts[2]
            return SOURCE_TO_FEATURE.get(f"camera{hand_position_idx}_{sensor_side}_tactile")
    return None


def _compute_state_action_dims(num_robots: int, no_state: bool) -> tuple[int, int]:
    state_dim = num_robots if no_state else (num_robots * 7 + (6 if num_robots >= 2 else 0))
    action_dim = num_robots * 10
    return state_dim, action_dim


def _build_episode_context(
    plan_episode: dict,
    demos_path: Path,
    visual_out_res: tuple[int, int],
    tactile_out_res: tuple[int, int],
    use_mask: bool,
    use_inpaint_tag: bool,
    use_tactile_img: bool,
    tag_scale: float,
    fisheye_mask_params: Optional[dict],
    num_robots: int,
    smooth_sigma: float,
):
    cameras = plan_episode["cameras"]
    grippers = plan_episode["grippers"]
    video_start, video_end = cameras[0]["video_start_end"]
    n_frames = int(video_end - video_start)
    if n_frames <= 0:
        raise ValueError("Episode has no frames")

    gripper_widths = []
    init_mats = []
    curr_mats_all = []
    for rid in range(num_robots):
        g = grippers[rid]
        eef_pose = np.asarray(g["quest_pose"], dtype=np.float32)[video_start:video_end]
        widths = np.asarray(g["gripper_width"], dtype=np.float32)[video_start:video_end]
        widths = widths.reshape(-1)
        if len(eef_pose) != n_frames or len(widths) != n_frames:
            raise ValueError(f"Robot {rid} trajectory length mismatch")
        mats = [pose_to_mat(eef_pose[t]) for t in range(n_frames)]
        mats = _smooth_pose_matrices(mats, sigma=smooth_sigma)
        init_mats.append(np.array(mats[0], copy=True))
        curr_mats_all.append(mats)
        gripper_widths.append(widths)

    visual_resize_tf = get_fisheye_image_transform(in_res=(224, 224), out_res=visual_out_res)
    camera_sources = []
    for cam_idx, camera in enumerate(cameras):
        usage_name = camera.get("usage_name", f"camera{cam_idx}")
        dataset_name = _resolve_dataset_name(usage_name, camera, use_tactile_img)
        if dataset_name is None:
            continue

        video_path = demos_path / camera["image_folder"]
        if not video_path.is_dir():
            raise FileNotFoundError(f"Image folder not found: {video_path}")

        hand = _get_hand_from_usage_name(usage_name)
        img_files = _load_image_files_from_folder(video_path, hand, video_path.parent)
        if not img_files:
            raise FileNotFoundError(f"No images in {video_path}")
        frame_files = img_files[video_start:video_end]
        if len(frame_files) != n_frames:
            raise ValueError(
                f"Frame count mismatch for {usage_name}: expected {n_frames}, got {len(frame_files)}"
            )

        probe = cv2.imread(str(frame_files[0]))
        if probe is None:
            raise RuntimeError(f"Failed to read {frame_files[0]}")
        actual_iw, actual_ih = probe.shape[1], probe.shape[0]
        is_visual = "visual" in usage_name
        if is_visual:
            resize_tf = visual_resize_tf
        else:
            if use_tactile_img:
                resize_tf = get_tactile_image_transform(in_res=(actual_iw, actual_ih), out_res=tactile_out_res)
            else:
                resize_tf = get_fisheye_image_transform(in_res=(actual_iw, actual_ih), out_res=tactile_out_res)

        tag_detection_results = None
        if is_visual:
            demo_dir = video_path.parent
            aruco_pkl_path = (
                demo_dir / "tag_detection_right.pkl"
                if "right" in usage_name
                else demo_dir / "tag_detection_left.pkl"
            )
            if aruco_pkl_path.exists():
                try:
                    tag_detection_results = pickle.load(aruco_pkl_path.open("rb"))
                except Exception:
                    tag_detection_results = None

        camera_sources.append(
            {
                "usage_name": usage_name,
                "dataset_name": dataset_name,
                "frame_files": frame_files,
                "resize_tf": resize_tf,
                "is_visual": is_visual,
                "tag_detection_results": tag_detection_results,
                "last_detected_corners": {},
                "video_start": video_start,
                "use_inpaint_tag": use_inpaint_tag,
                "use_mask": use_mask,
                "tag_scale": tag_scale,
                "fisheye_mask_params": fisheye_mask_params,
            }
        )

    return {
        "n_frames": n_frames,
        "gripper_widths": gripper_widths,
        "init_mats": init_mats,
        "curr_mats_all": curr_mats_all,
        "camera_sources": camera_sources,
    }


def _build_state_for_frame(t: int, num_robots: int, no_state: bool, init_mats, curr_mats_all, gripper_widths) -> list[float]:
    state: list[float] = []
    if no_state:
        for rid in range(num_robots):
            state.append(float(gripper_widths[rid][t]))
        return state

    for rid in range(num_robots):
        c2w = curr_mats_all[rid][t]
        c2i = np.linalg.inv(init_mats[rid]) @ c2w
        state.extend(mat_to_pose(c2i))
        state.append(float(gripper_widths[rid][t]))
    if num_robots >= 2:
        state.extend(mat_to_pose(np.linalg.inv(curr_mats_all[1][t]) @ curr_mats_all[0][t]))
    return state


def _build_action_for_frame(t: int, n_frames: int, num_robots: int, curr_mats_all, gripper_widths, action_dim: int) -> np.ndarray:
    if t >= n_frames - 1:
        return np.zeros(action_dim, dtype=np.float32)
    act: list[float] = []
    for rid in range(num_robots):
        c2w = curr_mats_all[rid][t]
        n2w = curr_mats_all[rid][t + 1]
        n2c = np.linalg.inv(c2w) @ n2w
        pos3 = mat_to_pose(n2c)[:3]
        r1, r2 = n2c[:3, 0], n2c[:3, 1]
        act.extend(np.concatenate([pos3, r1, r2]).tolist())
        act.append(float(gripper_widths[rid][t]))
    return np.asarray(act[:action_dim], dtype=np.float32)


def _load_camera_image_for_frame(src: dict, local_idx: int) -> np.ndarray:
    img_path = src["frame_files"][local_idx]
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return np.zeros((224, 224, 3), dtype=np.uint8)
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if src["is_visual"]:
        frame_idx = src["video_start"] + local_idx
        if src["use_inpaint_tag"] and src["tag_detection_results"] is not None and frame_idx < len(src["tag_detection_results"]):
            this_det = src["tag_detection_results"][frame_idx]
            current_frame_corners = []
            if "tag_dict" in this_det and this_det["tag_dict"]:
                for tag_id, tag_info in this_det["tag_dict"].items():
                    if "corners" in tag_info:
                        corners = tag_info["corners"]
                        current_frame_corners.append(corners)
                        src["last_detected_corners"][tag_id] = corners
            for tag_id, cached_corners in src["last_detected_corners"].items():
                if tag_id in this_det.get("tag_dict", {}):
                    continue
                jittered = [[c[0] + random.uniform(-2, 2), c[1] + random.uniform(-2, 2)] for c in cached_corners]
                current_frame_corners.append(jittered)
            for corners in current_frame_corners:
                img = inpaint_tag(img, corners=corners, tag_scale=src["tag_scale"])

        if src["use_mask"] and src["fisheye_mask_params"]:
            radius = get_mandatory_config(src["fisheye_mask_params"], "radius", "convert_raw_to_lerobot_stream")
            center = src["fisheye_mask_params"].get("center")
            fill_color = get_mandatory_config(src["fisheye_mask_params"], "fill_color", "convert_raw_to_lerobot_stream")
            img = draw_fisheye_mask(img, radius=radius, center=center, fill_color=fill_color)

    return src["resize_tf"](img)


def main():
    parser = argparse.ArgumentParser(description="Raw Data -> LeRobot (streaming, low-memory)")
    parser.add_argument("--task_name", type=str, default=_DEFAULT_TASK_NAME, help="task name under data/{task_name}")
    parser.add_argument("--output_repo_id", type=str, default=_DEFAULT_OUTPUT_REPO_ID, help="default: chaoyi/{task_name}")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fps", type=int, default=_DEFAULT_FPS)
    parser.add_argument("--language_instruction", type=str, nargs="+", default=None)
    parser.add_argument(
        "--single_arm",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_SINGLE_ARM,
        help="default follows DATA_CONVERT_CONFIG.single_arm",
    )
    parser.add_argument("--smooth_sigma", type=float, default=_DEFAULT_SMOOTH_SIGMA)
    parser.add_argument(
        "--no_state",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_NO_STATE,
        help="default follows DATA_CONVERT_CONFIG.no_state",
    )
    parser.add_argument("--state_dim", type=int, default=_DEFAULT_STATE_DIM)
    parser.add_argument("--action_dim", type=int, default=_DEFAULT_ACTION_DIM)
    parser.add_argument(
        "--use_tactile_img",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_USE_TACTILE_IMG,
        help="default follows DATA_CONVERT_CONFIG.use_tactile_img",
    )
    parser.add_argument(
        "--use_mask",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_USE_MASK,
        help="default follows DATA_CONVERT_CONFIG.use_mask",
    )
    parser.add_argument("--fisheye_radius", type=int, default=_DEFAULT_FISHEYE_RADIUS)
    parser.add_argument("--fisheye_center", type=int, nargs=2, default=_DEFAULT_FISHEYE_CENTER, metavar=("X", "Y"))
    parser.add_argument("--fisheye_fill_color", type=int, nargs=3, default=_DEFAULT_FISHEYE_FILL_COLOR, metavar=("R", "G", "B"))
    parser.add_argument(
        "--use_inpaint_tag",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_USE_INPAINT_TAG,
        help="default follows DATA_CONVERT_CONFIG.use_inpaint_tag",
    )
    parser.add_argument("--tag_scale", type=float, default=_DEFAULT_TAG_SCALE)
    parser.add_argument("--image_writer_threads", type=int, default=_DEFAULT_IMAGE_WRITER_THREADS)
    parser.add_argument("--image_writer_processes", type=int, default=_DEFAULT_IMAGE_WRITER_PROCESSES)
    parser.add_argument("--episode_begin", type=int, default=_DEFAULT_EPISODE_BEGIN)
    parser.add_argument("--episode_end", type=int, default=_DEFAULT_EPISODE_END)
    args = parser.parse_args()
    if not args.task_name:
        parser.error("task_name is required (or set DATA_CONVERT_CONFIG.task_name in training config)")

    input_path = PROJECT_ROOT / "data" / args.task_name
    demos_path = input_path / "demos"
    plan_path = input_path / "dataset_plan.pkl"
    if not plan_path.exists():
        print(f"错误: 未找到 {plan_path}，请先运行 07_generate_dataset_plan.py")
        sys.exit(1)

    plan_full = pickle.load(plan_path.open("rb"))
    n_full = len(plan_full)
    begin = max(0, int(args.episode_begin))
    end = n_full if args.episode_end is None else min(int(args.episode_end), n_full)
    if begin >= end:
        print(f"错误: episode 范围无效 begin={begin}, end={end}（共 {n_full} 集）")
        sys.exit(1)
    plan = plan_full[begin:end]

    if args.language_instruction is not None:
        language_instruction = args.language_instruction
    elif HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_PROMPT"):
        language_instruction = list(training_config.DATA_CONVERT_PROMPT)
    else:
        language_instruction = ["perform manipulation task"]

    first_episode = plan_full[0]
    n_grippers = len(first_episode["grippers"])
    n_cameras = len(first_episode["cameras"])
    if args.single_arm:
        num_robots, num_cameras = 1, 1
    else:
        num_robots, num_cameras = n_grippers, n_cameras

    auto_state_dim, auto_action_dim = _compute_state_action_dims(num_robots, args.no_state)
    state_dim = args.state_dim if args.state_dim is not None else auto_state_dim
    action_dim = args.action_dim if args.action_dim is not None else auto_action_dim
    output_repo_id = args.output_repo_id or f"chaoyi/{args.task_name}"
    img_size = (224, 224, 3)

    fisheye_mask_params = None
    if args.use_mask:
        fisheye_mask_params = {
            "radius": args.fisheye_radius,
            "center": args.fisheye_center,
            "fill_color": args.fisheye_fill_color,
        }

    print(f"\n{'=' * 60}")
    print("Raw -> LeRobot (streaming)")
    print(f"输入: {input_path}")
    print(f"输出: {output_repo_id}")
    print(f"Episodes (本段): {len(plan)}, Robots: {num_robots}, Cameras: {num_cameras}")
    print(f"state_dim={state_dim}, action_dim={action_dim}")
    print(f"image_writer_threads={args.image_writer_threads}, image_writer_processes={args.image_writer_processes}")
    print(f"{'=' * 60}\n")

    out_root = HF_LEROBOT_HOME / output_repo_id
    if args.overwrite and out_root.exists():
        print(f"[overwrite] 删除已有输出目录: {out_root}")
        shutil.rmtree(out_root)

    dataset = LeRobotDataset.create(
        repo_id=output_repo_id,
        fps=args.fps,
        robot_type="single_arm" if args.single_arm else "bimanual",
        features={
            **{
                feat_key: {"dtype": "image", "shape": img_size, "names": ["height", "width", "channel"]}
                for _, feat_key in IMAGE_KEYS
            },
            "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": ["observation.state"]},
            "actions": {"dtype": "float32", "shape": (action_dim,), "names": ["actions"]},
        },
        use_videos=False,
        image_writer_threads=max(1, int(args.image_writer_threads)),
        image_writer_processes=max(1, int(args.image_writer_processes)),
    )

    total_frames = 0
    fail_count = 0
    for ep_idx, plan_episode in enumerate(tqdm(plan, desc="Converting(stream)")):
        try:
            ep_ctx = _build_episode_context(
                plan_episode=plan_episode,
                demos_path=demos_path,
                visual_out_res=(224, 224),
                tactile_out_res=(224, 224),
                use_mask=args.use_mask,
                use_inpaint_tag=args.use_inpaint_tag,
                use_tactile_img=args.use_tactile_img,
                tag_scale=args.tag_scale,
                fisheye_mask_params=fisheye_mask_params,
                num_robots=num_robots,
                smooth_sigma=args.smooth_sigma,
            )
        except Exception as e:
            fail_count += 1
            print(f"\n警告: 跳过 episode {ep_idx}: {repr(e)} (fail #{fail_count})")
            if fail_count <= 5:
                print(traceback.format_exc())
            continue

        n_frames = ep_ctx["n_frames"]
        init_mats = ep_ctx["init_mats"]
        curr_mats_all = ep_ctx["curr_mats_all"]
        gripper_widths = ep_ctx["gripper_widths"]
        camera_sources = ep_ctx["camera_sources"]

        for t in range(n_frames):
            frame = {}
            frame["task"] = language_instruction[min(t, len(language_instruction) - 1)]
            for _, feat_key in IMAGE_KEYS:
                frame[feat_key] = np.zeros(img_size, dtype=np.uint8)
            for src in camera_sources:
                img = _load_camera_image_for_frame(src, t)
                frame[src["dataset_name"]] = _process_image(img, 224, 224)

            state = _build_state_for_frame(t, num_robots, args.no_state, init_mats, curr_mats_all, gripper_widths)
            if len(state) != state_dim:
                raise ValueError(f"state dim {len(state)} != {state_dim}")
            frame["observation.state"] = np.asarray(state, dtype=np.float32)
            frame["actions"] = _build_action_for_frame(t, n_frames, num_robots, curr_mats_all, gripper_widths, action_dim)
            dataset.add_frame(frame)
            total_frames += 1

        dataset.save_episode()

    print(f"\n{'=' * 60}")
    print(f"转换完成: {len(plan)} episodes, {total_frames} frames")
    print(f"保存位置: {dataset.root}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
