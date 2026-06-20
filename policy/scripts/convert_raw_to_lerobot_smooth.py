#!/usr/bin/env python3
"""
将采集的原始数据（Raw Data）直接转换为 LeRobot 格式
省去中间生成 .zarr.zip 的步骤，一步到位完成转换

流程: Raw Data (demos + dataset_plan.pkl) → LeRobot 格式
替代原流程: Raw Data → 08_generate_replay_buffer → .zarr.zip → convert_zarr_to_lerobot_smooth → LeRobot

分段转换后合并：见 policy/scripts/run_convert_chunks.sh 与 policy/scripts/merge_lerobot_repos.py。
续跑同一 output_repo_id：已写到 .../eric/<base>_chunkNNN 后，下一段用
  episode_begin = (NNN + 1) * chunk_size，
  chunk_index_offset = NNN + 1
（chunk_size 须与之前分段一致；仅重跑某一 chunk 时用 episode_end = begin + chunk_size。）

单独使用方法：
python policy/scripts/convert_raw_to_lerobot_smooth.py --task_name <你的任务名>

多数默认值来自 openpi.training.config.DATA_CONVERT_CONFIG（与 run_data_collection_pipeline_le.py 一致）。
LeRobot 根目录：DATA_CONVERT_CONFIG.hf_lerobot_home → 环境变量 HF_LEROBOT_HOME（须在 import lerobot 前设置，脚本已处理）。
LeRobot 体积：lerobot_jpeg_quality 1–100 为 JPEG 临时帧；0 为库默认 PNG。

示例：已在 .../eric/black_smash_0509_r_chunk003 后接着转（chunk_size=50 时 chunk003 为 [150,200)）：

python3 scripts/convert_raw_to_lerobot_smooth.py \
  --task_name blue_clean_middle_0608 \
  --output_repo_id blue_clean_middle_0608 \
  --episode_begin 250 \
  --chunk_size 50 \
  --chunk_index_offset 5

YOUR_RAW_DIR 须与 VB-VLA/data/<该名>/dataset_plan.pkl 一致。若只重跑 chunk005：
--episode_begin 250 --episode_end 300 --chunk_index_offset 5 --overwrite
"""

import argparse
import gc
import shutil
import sys
import os
import re
import csv
import pickle
from pathlib import Path
from collections import defaultdict
from typing import Optional
import traceback

import numpy as np
import cv2
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d

# 路径设置
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_POLICY_SRC = PROJECT_ROOT / "policy" / "src"
if _POLICY_SRC.is_dir() and str(_POLICY_SRC) not in sys.path:
    sys.path.insert(0, str(_POLICY_SRC))

# 必须在 import lerobot 之前设置 HF_LEROBOT_HOME（lerobot.constants 会读环境变量）
try:
    from openpi.training import config as training_config
    HAS_TRAINING_CONFIG = True
    _dcc0 = getattr(training_config, "DATA_CONVERT_CONFIG", None)
    _hf0 = getattr(_dcc0, "hf_lerobot_home", None) if _dcc0 is not None else None
    if _hf0:
        os.environ["HF_LEROBOT_HOME"] = str(Path(_hf0).expanduser())
except ImportError:
    HAS_TRAINING_CONFIG = False
    training_config = None  # type: ignore[assignment]

from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from utils.pose_util import pose_to_mat, mat_to_pose
from utils.config_utils import get_mandatory_config

# 默认值与 openpi.training.config.DATA_CONVERT_CONFIG 对齐（无 config 时用下列字面量）
_DEFAULT_SINGLE_ARM = False
_DEFAULT_IMAGE_WRITER_THREADS = 6
_DEFAULT_IMAGE_WRITER_PROCESSES = 3
_DEFAULT_LEROBOT_JPEG_QUALITY = 94
_DEFAULT_FPS = 30
_DEFAULT_SMOOTH_SIGMA = 1.0
_DEFAULT_NO_STATE = False
_DEFAULT_USE_TACTILE_IMG = True
_DEFAULT_USE_MASK = False
_DEFAULT_USE_INPAINT_TAG = True
_DEFAULT_TAG_SCALE = 1.3
_DEFAULT_FISHEYE_RADIUS = 390
_DEFAULT_FISHEYE_CENTER = None  # type: Optional[tuple]
_DEFAULT_FISHEYE_FILL_COLOR = [0, 0, 0]
_DEFAULT_EPISODE_BEGIN = 0
_DEFAULT_EPISODE_END = None  # type: Optional[int]
_DEFAULT_CHUNK_SIZE = 30
_DEFAULT_LEROBOT_OVERWRITE = False
_DEFAULT_VISUAL_OUT = (224, 224)
_DEFAULT_TACTILE_OUT = (224, 224)
_DEFAULT_STATE_DIM: Optional[int] = None
_DEFAULT_ACTION_DIM: Optional[int] = None
if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_CONFIG"):
    _dcc = training_config.DATA_CONVERT_CONFIG
    _DEFAULT_SINGLE_ARM = bool(_dcc.single_arm)
    _DEFAULT_IMAGE_WRITER_THREADS = int(_dcc.image_writer_threads)
    _DEFAULT_IMAGE_WRITER_PROCESSES = int(_dcc.image_writer_processes)
    _DEFAULT_LEROBOT_JPEG_QUALITY = int(getattr(_dcc, "lerobot_jpeg_quality", 94))
    _DEFAULT_FPS = int(_dcc.fps)
    _DEFAULT_SMOOTH_SIGMA = float(_dcc.smooth_sigma)
    _DEFAULT_NO_STATE = bool(_dcc.no_state)
    _DEFAULT_USE_TACTILE_IMG = bool(_dcc.use_tactile_img)
    _DEFAULT_USE_MASK = bool(_dcc.use_mask)
    _DEFAULT_USE_INPAINT_TAG = bool(_dcc.use_inpaint_tag)
    _DEFAULT_TAG_SCALE = float(_dcc.tag_scale)
    _DEFAULT_FISHEYE_RADIUS = int(_dcc.fisheye_mask_radius)
    _DEFAULT_FISHEYE_CENTER = _dcc.fisheye_mask_center
    _DEFAULT_FISHEYE_FILL_COLOR = list(_dcc.fisheye_mask_fill_color)
    _DEFAULT_EPISODE_BEGIN = int(_dcc.episode_begin)
    _DEFAULT_EPISODE_END = _dcc.episode_end
    _DEFAULT_CHUNK_SIZE = int(getattr(_dcc, "lerobot_chunk_size", 30))
    _DEFAULT_LEROBOT_OVERWRITE = bool(getattr(_dcc, "lerobot_overwrite", False))
    _DEFAULT_VISUAL_OUT = tuple(_dcc.visual_out_res)
    _DEFAULT_TACTILE_OUT = tuple(_dcc.tactile_out_res)
    _DEFAULT_STATE_DIM = getattr(_dcc, "state_dim", None)
    _DEFAULT_ACTION_DIM = getattr(_dcc, "action_dim", None)


def _resolve_output_repo_id(task_name: str, cli_repo_id: Optional[str]) -> str:
    """CLI > DATA_CONVERT_CONFIG.output_repo_id > 默认 repo_id。

    若 hf_lerobot_home 末级目录已是「命名空间」（不是 huggingface 的 lerobot 根目录名
    `lerobot`），则默认 repo_id 只用 task_name，避免 .../eric/chaoyi/task 多一层。
    若 hf_lerobot_home 末级为 `lerobot`（标准缓存根），则沿用 chaoyi/{task_name}。
    """
    if cli_repo_id is not None:
        return cli_repo_id
    if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_CONFIG"):
        dcc = training_config.DATA_CONVERT_CONFIG
        if getattr(dcc, "output_repo_id", None):
            return str(dcc.output_repo_id)
        hfh = getattr(dcc, "hf_lerobot_home", None)
        if hfh:
            try:
                leaf = Path(str(hfh)).expanduser().resolve().name
                if leaf != "lerobot":
                    return task_name
            except Exception:
                pass
    return f"chaoyi/{task_name}"


from utils.cv_util import (
    get_fisheye_image_transform,
    get_tactile_image_transform,
    inpaint_tag,
    draw_fisheye_mask,
)


def _patch_lerobot_jpeg_frame_writer(quality: int) -> None:
    """让 LeRobot 将临时帧存为 JPEG（并嵌入 Parquet），显著小于默认 PNG。

    需同时改 utils 与 lerobot_dataset 中的 DEFAULT_IMAGE_PATH 绑定，以及两处 write_image 引用。
    """
    if quality < 1 or quality > 100:
        return

    import PIL.Image
    import lerobot.common.datasets.image_writer as lerobot_iw
    import lerobot.common.datasets.lerobot_dataset as lerobot_ld
    import lerobot.common.datasets.utils as lerobot_utils

    _jpg_path = "images/{image_key}/episode_{episode_index:06d}/frame_{frame_index:06d}.jpg"
    lerobot_utils.DEFAULT_IMAGE_PATH = _jpg_path
    lerobot_ld.DEFAULT_IMAGE_PATH = _jpg_path

    def write_image_jpeg(image, fpath: Path) -> None:
        try:
            if isinstance(image, np.ndarray):
                img = lerobot_iw.image_array_to_pil_image(image)
            elif isinstance(image, PIL.Image.Image):
                img = image
            else:
                raise TypeError(f"Unsupported image type: {type(image)}")
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(
                fpath,
                format="JPEG",
                quality=int(quality),
                optimize=False,
                subsampling=2,
            )
        except Exception as e:
            print(f"Error writing JPEG image {fpath}: {e}")

    lerobot_iw.write_image = write_image_jpeg
    lerobot_ld.write_image = write_image_jpeg


# ============================================================================
# LeRobot 输出格式映射
# ============================================================================
IMAGE_KEYS = [
    ("camera0_rgb", "observation.images.camera0"),
    ("camera1_rgb", "observation.images.camera1"),
    ("camera0_left_tactile", "observation.images.tactile_left_0"),
    ("camera0_right_tactile", "observation.images.tactile_right_0"),
    ("camera1_left_tactile", "observation.images.tactile_left_1"),
    ("camera1_right_tactile", "observation.images.tactile_right_1"),
]


def _process_image(img, target_h=224, target_w=224):
    """处理图像为标准格式"""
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


def _smooth_pose_matrices(mats, sigma=2.0):
    """对 SE(3) 位姿矩阵序列进行高斯平滑"""
    if sigma <= 0 or len(mats) < 3:
        return mats
    n = len(mats)
    mat_arr = np.stack(mats)
    trans = mat_arr[:, :3, 3]
    trans_smooth = gaussian_filter1d(trans, sigma=sigma, axis=0)
    rot = mat_arr[:, :3, :3]
    rot_smooth = gaussian_filter1d(rot, sigma=sigma, axis=0)
    smoothed = []
    for t in range(n):
        U, _, Vt = np.linalg.svd(rot_smooth[t])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        mat = np.eye(4)
        mat[:3, :3] = R
        mat[:3, 3] = trans_smooth[t]
        smoothed.append(mat)
    return smoothed


def _load_image_files_from_folder(video_path: Path, hand: str, demo_dir: Path) -> list:
    """从图像文件夹加载有序图像文件列表"""
    csv_file = demo_dir / f"{hand}_hand_timestamps.csv"
    img_files = []
    csv_has_filename = False

    if csv_file.exists():
        with csv_file.open("r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            csv_has_filename = "filename" in fieldnames
            if csv_has_filename:
                for row in reader:
                    filename = row.get("filename", "")
                    if filename:
                        img_path = video_path / filename
                        if img_path.exists():
                            img_files.append(img_path)
                        else:
                            img_path_alt = video_path / Path(filename).name
                            if img_path_alt.exists():
                                img_files.append(img_path_alt)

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


def _scale_corners_to_target_image(
    corners, det_image_size: Optional[tuple], target_wh: tuple
) -> np.ndarray:
    """Scale ArUco corners from detection image size to current image size."""
    arr = np.asarray(corners, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return arr

    tgt_w, tgt_h = int(target_wh[0]), int(target_wh[1])
    if tgt_w <= 0 or tgt_h <= 0:
        return arr

    if not det_image_size:
        # Backward-compat fallback for old tag_detection pkl:
        # if corners are obviously larger than current image, assume they came from
        # raw center visual crop (1280x800 from 3840x800).
        max_x = float(np.max(arr[:, 0])) if arr.size else 0.0
        max_y = float(np.max(arr[:, 1])) if arr.size else 0.0
        if max_x > tgt_w * 1.2 or max_y > tgt_h * 1.2:
            det_w, det_h = 1280, 800
        else:
            return arr
    else:
        det_w, det_h = int(det_image_size[0]), int(det_image_size[1])

    if det_w <= 0 or det_h <= 0:
        return arr

    sx = float(tgt_w) / float(det_w)
    sy = float(tgt_h) / float(det_h)
    if sx == 1.0 and sy == 1.0:
        return arr

    scaled = arr.copy()
    scaled[:, 0] *= sx
    scaled[:, 1] *= sy
    return scaled


# ============================================================================
# 从原始数据加载单个 Episode
# ============================================================================
def load_episode_from_raw(
    plan_episode: dict,
    demos_path: Path,
    visual_out_res: tuple,
    tactile_out_res: tuple,
    visual_input_res: tuple,
    tactile_input_res: Optional[tuple],
    use_mask: bool,
    use_inpaint_tag: bool,
    use_tactile_img: bool,
    tag_scale: float,
    fisheye_mask_params: Optional[dict],
) -> dict:
    """
    从原始数据加载一个 episode 的所有数据（机器人状态 + 图像）
    返回格式与 zarr 中单 episode 切片一致，供后续 LeRobot 帧构建使用
    """
    grippers = plan_episode["grippers"]
    cameras = plan_episode["cameras"]

    video_start, video_end = cameras[0]["video_start_end"]
    n_frames = video_end - video_start

    episode_data = {}

    # ----- 机器人状态 -----
    for gripper_id, gripper in enumerate(grippers):
        eef_pose = gripper["quest_pose"]
        eef_pos = eef_pose[..., :3].astype(np.float32)
        eef_rot = eef_pose[..., 3:].astype(np.float32)
        gripper_widths = np.expand_dims(gripper["gripper_width"], axis=-1).astype(np.float32)

        robot_name = f"robot{gripper_id}"
        episode_data[f"{robot_name}_eef_pos"] = eef_pos[video_start:video_end]
        episode_data[f"{robot_name}_eef_rot_axis_angle"] = eef_rot[video_start:video_end]
        episode_data[f"{robot_name}_gripper_width"] = gripper_widths[video_start:video_end]

    iw, ih = visual_input_res
    visual_resize_tf = get_fisheye_image_transform(in_res=(iw, ih), out_res=visual_out_res)

    # ----- 图像 -----
    for cam_id, camera in enumerate(cameras):
        video_path_rel = camera["image_folder"]
        video_path = demos_path / video_path_rel
        if not video_path.is_dir():
            raise FileNotFoundError(f"Image folder not found: {video_path}")

        usage_name = camera.get("usage_name", f"camera{cam_id}")
        hand = _get_hand_from_usage_name(usage_name)

        img_files = _load_image_files_from_folder(video_path, hand, video_path.parent)
        if not img_files:
            raise FileNotFoundError(f"No images in {video_path}")

        # 只取本 episode 的帧范围
        frame_files = img_files[video_start:video_end]
        if len(frame_files) != n_frames:
            raise ValueError(
                f"Frame count mismatch: expected {n_frames}, got {len(frame_files)} "
                f"for {usage_name} in {video_path}"
            )

        img0 = cv2.imread(str(frame_files[0]))
        if img0 is None:
            raise RuntimeError(f"Failed to read {frame_files[0]}")
        actual_iw, actual_ih = img0.shape[1], img0.shape[0]

        if "visual" in usage_name:
            resize_tf = visual_resize_tf
        else:
            if use_tactile_img and tactile_input_res:
                resize_tf = get_tactile_image_transform(
                    in_res=(actual_iw, actual_ih), out_res=tactile_out_res
                )
            else:
                resize_tf = get_fisheye_image_transform(
                    in_res=(actual_iw, actual_ih), out_res=tactile_out_res
                )

        hand_position_idx = _get_hand_position_idx(usage_name, camera)

        if "visual" in usage_name:
            dataset_name = f"camera{hand_position_idx}_rgb"
        elif "tactile" in usage_name:
            if not use_tactile_img:
                continue
            parts = usage_name.split("_")
            if len(parts) >= 4 and parts[1] == "hand" and parts[3] == "tactile":
                sensor_side = parts[2]
                dataset_name = f"camera{hand_position_idx}_{sensor_side}_tactile"
            else:
                continue
        else:
            continue

        demo_dir = video_path.parent
        aruco_pkl_path = (
            demo_dir / "tag_detection_right.pkl"
            if ("right" in usage_name and "visual" in usage_name)
            else demo_dir / "tag_detection_left.pkl"
        )
        tag_detection_results = None
        if aruco_pkl_path.exists():
            try:
                tag_detection_results = pickle.load(open(aruco_pkl_path, "rb"))
            except Exception:
                pass

        last_detected_corners = {}
        images = []
        for local_idx, img_path in enumerate(frame_files):
            frame_idx = video_start + local_idx
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                images.append(np.zeros(visual_out_res + (3,), dtype=np.uint8))
                continue
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            if "visual" in usage_name:
                if use_inpaint_tag and tag_detection_results is not None and frame_idx < len(tag_detection_results):
                    this_det = tag_detection_results[frame_idx]
                    current_frame_corners = []
                    det_image_size = this_det.get("det_image_size")
                    if "tag_dict" in this_det and this_det["tag_dict"]:
                        for tag_id, tag_info in this_det["tag_dict"].items():
                            if "corners" in tag_info:
                                corners = _scale_corners_to_target_image(
                                    corners=tag_info["corners"],
                                    det_image_size=det_image_size,
                                    target_wh=(img.shape[1], img.shape[0]),
                                )
                                current_frame_corners.append(corners)
                                last_detected_corners[tag_id] = corners
                    for tag_id, cached_corners in last_detected_corners.items():
                        tag_detected_in_current = tag_id in this_det.get("tag_dict", {})
                        if not tag_detected_in_current:
                            import random
                            jittered_corners = [
                                [c[0] + random.uniform(-2, 2), c[1] + random.uniform(-2, 2)]
                                for c in cached_corners
                            ]
                            current_frame_corners.append(jittered_corners)
                    for corners in current_frame_corners:
                        img = inpaint_tag(img, corners=corners, tag_scale=tag_scale)

                if use_mask and fisheye_mask_params:
                    radius = get_mandatory_config(fisheye_mask_params, "radius", "convert_raw_to_lerobot")
                    center = fisheye_mask_params.get("center")
                    fill_color = get_mandatory_config(fisheye_mask_params, "fill_color", "convert_raw_to_lerobot")
                    img = draw_fisheye_mask(img, radius=radius, center=center, fill_color=fill_color)

            img = resize_tf(img)
            images.append(img)

        episode_data[dataset_name] = np.stack(images, axis=0)

    return episode_data


# ============================================================================
# 构建 LeRobot 帧（从 episode_data）
# ============================================================================
def build_lerobot_frames(
    episode_data: dict,
    num_robots: int,
    state_dim: int,
    action_dim: int,
    language_instruction: list,
    smooth_sigma: float,
    no_state: bool,
    img_size: tuple,
) -> list:
    """从 episode_data 构建 LeRobot 帧列表"""
    ep_len = len(episode_data["robot0_eef_pos"])

    init_mats = []
    curr_mats_all = []
    for i in range(num_robots):
        pos = episode_data.get(f"robot{i}_eef_pos")
        rot = episode_data.get(f"robot{i}_eef_rot_axis_angle")
        if pos is not None and rot is not None:
            poses = np.concatenate([pos, rot], axis=-1)
            init_mats.append(pose_to_mat(poses[0]))
            curr_mats_all.append([pose_to_mat(poses[t]) for t in range(ep_len)])
        else:
            init_mats.append(np.eye(4))
            curr_mats_all.append([np.eye(4)] * ep_len)

    for i in range(num_robots):
        curr_mats_all[i] = _smooth_pose_matrices(curr_mats_all[i], sigma=smooth_sigma)

    frames = []
    for t in range(ep_len):
        f = {}
        f["task"] = language_instruction[min(t, len(language_instruction) - 1)]

        for src_key, feat_key in IMAGE_KEYS:
            if src_key in episode_data:
                img = _process_image(episode_data[src_key][t], img_size[0], img_size[1])
                f[feat_key] = img
            else:
                f[feat_key] = np.zeros(img_size, dtype=np.uint8)

        state = []
        if no_state:
            for i in range(num_robots):
                gk = f"robot{i}_gripper_width"
                g = episode_data.get(gk)
                state.append(float(g[t][0]) if g is not None else 0.0)
        else:
            for i in range(num_robots):
                c2w = curr_mats_all[i][t]
                c2i = np.linalg.inv(init_mats[i]) @ c2w
                state.extend(mat_to_pose(c2i))
                gk = f"robot{i}_gripper_width"
                g = episode_data.get(gk)
                state.append(float(g[t][0]) if g is not None else 0.0)
            if num_robots >= 2:
                state.extend(mat_to_pose(np.linalg.inv(curr_mats_all[1][t]) @ curr_mats_all[0][t]))

        assert len(state) == state_dim, f"state dim {len(state)} != {state_dim}"
        f["observation.state"] = np.asarray(state, dtype=np.float32)

        if t < ep_len - 1:
            act = []
            for i in range(num_robots):
                c2w = curr_mats_all[i][t]
                n2w = curr_mats_all[i][t + 1]
                n2c = np.linalg.inv(c2w) @ n2w
                pos3 = mat_to_pose(n2c)[:3]
                r1, r2 = n2c[:3, 0], n2c[:3, 1]
                act.extend(np.concatenate([pos3, r1, r2]))
                gk = f"robot{i}_gripper_width"
                g = episode_data.get(gk)
                act.extend(g[t] if g is not None else [0.0])
            f["actions"] = np.asarray(act[:action_dim], dtype=np.float32)
        else:
            f["actions"] = np.zeros(action_dim, dtype=np.float32)

        frames.append(f)

    return frames


def _compute_state_action_dims(num_robots: int, no_state: bool) -> tuple:
    """根据 num_robots 和 no_state 计算 state_dim 和 action_dim"""
    if no_state:
        state_dim = num_robots  # 每个机器人一个夹爪宽度
    else:
        # 每个机器人: 6(pose) + 1(gripper); 双臂时额外 +6(相对位姿)
        state_dim = num_robots * 7 + (6 if num_robots >= 2 else 0)
    # 每个机器人: 3(pos) + 3(r1) + 3(r2) + 1(gripper) = 10
    action_dim = num_robots * 10
    return state_dim, action_dim


# ============================================================================
# 主转换器
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="原始数据 → LeRobot 格式（跳过 zarr.zip 中间步骤）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ---- Task / output ----
    parser.add_argument("--task_name", type=str, required=True, help="任务名称（对应 data/{task_name}/）")
    parser.add_argument("--output_repo_id", type=str, default=None, help="输出 repo_id，默认 chaoyi/{task_name}")
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_LEROBOT_OVERWRITE,
        help="若 LeRobot 输出目录已存在则先删除（默认与 DATA_CONVERT_CONFIG.lerobot_overwrite 一致）",
    )
    # ---- Conversion settings ----
    parser.add_argument("--fps", type=int, default=_DEFAULT_FPS)
    parser.add_argument("--language_instruction", type=str, nargs="+", default=None)
    parser.add_argument(
        "--single_arm",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_SINGLE_ARM,
        help="单臂模式（默认与 DATA_CONVERT_CONFIG.single_arm 一致；可用 --no-single_arm 强制双臂）",
    )
    parser.add_argument("--smooth_sigma", type=float, default=_DEFAULT_SMOOTH_SIGMA)
    parser.add_argument(
        "--no_state",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_NO_STATE,
        help="no_state 模式（与 DATA_CONVERT_CONFIG.no_state 一致；关闭时用 --no-no_state）",
    )
    parser.add_argument("--state_dim", type=int, default=_DEFAULT_STATE_DIM, help="覆盖 state_dim")
    parser.add_argument("--action_dim", type=int, default=_DEFAULT_ACTION_DIM, help="覆盖 action_dim")
    # ---- Image processing (masking / inpainting) ----
    parser.add_argument(
        "--use_tactile_img",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_USE_TACTILE_IMG,
        help="是否写入触觉图（默认与 DATA_CONVERT_CONFIG.use_tactile_img 一致）",
    )
    parser.add_argument(
        "--use_mask",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_USE_MASK,
        help="是否对鱼眼 RGB 画圆遮罩（默认与 DATA_CONVERT_CONFIG.use_mask 一致）",
    )
    parser.add_argument("--fisheye_radius", type=int, default=_DEFAULT_FISHEYE_RADIUS)
    parser.add_argument(
        "--fisheye_center",
        type=int,
        nargs=2,
        default=_DEFAULT_FISHEYE_CENTER,
        metavar=("X", "Y"),
    )
    parser.add_argument(
        "--fisheye_fill_color",
        type=int,
        nargs=3,
        default=_DEFAULT_FISHEYE_FILL_COLOR,
        metavar=("R", "G", "B"),
    )
    parser.add_argument(
        "--use_inpaint_tag",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_USE_INPAINT_TAG,
        help="是否对 ArUco 做 inpaint（默认与 DATA_CONVERT_CONFIG.use_inpaint_tag 一致）",
    )
    parser.add_argument("--tag_scale", type=float, default=_DEFAULT_TAG_SCALE)
    parser.add_argument(
        "--image_writer_threads",
        type=int,
        default=_DEFAULT_IMAGE_WRITER_THREADS,
        help="LeRobot 图像写入线程数（过大易 OOM / exit -9）",
    )
    parser.add_argument(
        "--image_writer_processes",
        type=int,
        default=_DEFAULT_IMAGE_WRITER_PROCESSES,
        help="LeRobot 图像写入子进程数（过大易 OOM / exit -9）",
    )
    parser.add_argument(
        "--lerobot-jpeg-quality",
        type=int,
        default=_DEFAULT_LEROBOT_JPEG_QUALITY,
        help="LeRobot 写盘临时帧：1–100 为 JPEG quality（显著减小 Parquet）；0 为库默认 PNG",
    )
    parser.add_argument(
        "--episode_begin",
        type=int,
        default=_DEFAULT_EPISODE_BEGIN,
        help="只转换 plan 中 [begin, end) 区间（默认与 DATA_CONVERT_CONFIG.episode_begin 一致）",
    )
    parser.add_argument(
        "--episode_end",
        type=int,
        default=_DEFAULT_EPISODE_END,
        help="与 episode_begin 搭配，end 为开区间；默认与 DATA_CONVERT_CONFIG.episode_end（可为 None）",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=_DEFAULT_CHUNK_SIZE,
        help="自动分段转换时每段 episode 数（默认与 DATA_CONVERT_CONFIG.lerobot_chunk_size 一致）",
    )
    parser.add_argument(
        "--chunk_index_offset",
        type=int,
        default=0,
        help=(
            "续跑时 LeRobot 分段目录后缀起点：本 run 的第 j 个分段写入 "
            "_chunk{j + offset:03d}（与从 0 跑满全集时的命名对齐）。"
            "例 chunk_size=50、--episode_begin 200 时设 4，则从 black_smash_01_chunk004 起写。"
        ),
    )
    args = parser.parse_args()

    if int(args.lerobot_jpeg_quality) > 0:
        _patch_lerobot_jpeg_frame_writer(int(args.lerobot_jpeg_quality))
        print(f"LeRobot 临时帧将使用 JPEG quality={int(args.lerobot_jpeg_quality)}（.jpg → 嵌入 Parquet）")
    else:
        print("LeRobot 临时帧使用库默认 PNG（--lerobot-jpeg-quality 0）")

    data_dir = PROJECT_ROOT / "data"
    task_name = args.task_name
    input_path = data_dir / task_name
    demos_path = input_path / "demos"
    plan_path = input_path / "dataset_plan.pkl"

    if not plan_path.exists():
        print(f"错误: 未找到 {plan_path}，请先运行 07_generate_dataset_plan.py")
        sys.exit(1)

    plan_full = pickle.load(plan_path.open("rb"))
    n_full = len(plan_full)
    begin = max(0, int(args.episode_begin))
    end = n_full if args.episode_end is None else int(args.episode_end)
    end = min(end, n_full)
    if begin >= end:
        print(f"错误: episode 范围无效 begin={begin}, end={end}（共 {n_full} 集）")
        sys.exit(1)
    plan = plan_full[begin:end]
    print(f"加载 dataset_plan: 全集 {n_full} 集，本段 [{begin}, {end}) 共 {len(plan)} 集")
    if args.chunk_size < 1:
        print(f"错误: chunk_size 必须 >= 1，当前为 {args.chunk_size}")
        sys.exit(1)
    chunk_index_offset = int(args.chunk_index_offset)
    if chunk_index_offset < 0:
        print(f"错误: chunk_index_offset 必须 >= 0，当前为 {args.chunk_index_offset!r}")
        sys.exit(1)

    # 图像分辨率：与 DATA_CONVERT_CONFIG.visual_out_res / tactile_out_res 一致（通常由 01_crop_img 对齐）
    visual_out_res = _DEFAULT_VISUAL_OUT
    tactile_out_res = _DEFAULT_TACTILE_OUT
    use_mask = args.use_mask
    use_inpaint_tag = args.use_inpaint_tag
    use_tactile_img = args.use_tactile_img
    tag_scale = args.tag_scale
    fisheye_mask_params = None
    if use_mask:
        fisheye_mask_params = {
            "radius": args.fisheye_radius,
            "center": args.fisheye_center,
            "fill_color": args.fisheye_fill_color,
        }

    # 图像尺寸与 visual_out_res 一致；结构信息用全集第 0 集即可
    first_episode = plan_full[0]
    visual_input_res = visual_out_res
    tactile_input_res = tactile_out_res

    output_repo_id = _resolve_output_repo_id(task_name, args.output_repo_id)
    if args.language_instruction is not None:
        language_instruction = list(args.language_instruction)
    elif HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_CONFIG"):
        language_instruction = list(training_config.DATA_CONVERT_CONFIG.language_instruction)
    elif HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_PROMPT"):
        language_instruction = list(training_config.DATA_CONVERT_PROMPT)
    else:
        language_instruction = ["perform manipulation task"]

    n_grippers = len(first_episode["grippers"])
    n_cameras = len(first_episode["cameras"])
    if args.single_arm:
        num_robots, num_cameras = 1, 1
    else:
        num_robots, num_cameras = n_grippers, n_cameras

    # state/action 维度：优先根据实际数据自动计算，用户可用 --state_dim/--action_dim 覆盖
    auto_state_dim, auto_action_dim = _compute_state_action_dims(num_robots, args.no_state)
    if args.state_dim is not None and args.action_dim is not None:
        state_dim, action_dim = args.state_dim, args.action_dim
    else:
        state_dim, action_dim = auto_state_dim, auto_action_dim
        if args.state_dim is not None:
            state_dim = args.state_dim
        if args.action_dim is not None:
            action_dim = args.action_dim

    img_size = (visual_out_res[0], visual_out_res[1], 3)

    print(f"\n{'='*60}")
    print("原始数据 → LeRobot 直接转换（自动分段）")
    print(f"输入: {input_path}")
    print(f"HF_LEROBOT_HOME: {HF_LEROBOT_HOME}")
    print(f"输出基名 (repo_id): {output_repo_id}")
    print(f"预计数据集根目录: {HF_LEROBOT_HOME / output_repo_id}")
    print(f"Episodes (本次): {len(plan)}, Robots: {num_robots}, Cameras: {num_cameras}")
    print(f"state_dim={state_dim}, action_dim={action_dim}")
    print(f"chunk_size={args.chunk_size}, chunk_index_offset={chunk_index_offset}")
    print(
        f"image_writer_threads={args.image_writer_threads}, "
        f"image_writer_processes={args.image_writer_processes}"
    )
    print(f"{'='*60}\n")

    total_frames_all = 0
    total_episodes_all = 0
    total_fail_count = 0
    n_chunks = (len(plan) + args.chunk_size - 1) // args.chunk_size
    chunk_roots: list[str] = []

    def _chunk_repo_id(chunk_idx: int) -> str:
        eff = chunk_idx + chunk_index_offset
        if n_chunks > 1:
            return f"{output_repo_id}_chunk{eff:03d}"
        if chunk_index_offset > 0:
            return f"{output_repo_id}_chunk{eff:03d}"
        return output_repo_id

    for chunk_idx in range(n_chunks):
        c_begin = chunk_idx * args.chunk_size
        c_end = min((chunk_idx + 1) * args.chunk_size, len(plan))
        chunk_plan = plan[c_begin:c_end]
        chunk_global_begin = begin + c_begin
        chunk_global_end = begin + c_end
        chunk_repo_id = _chunk_repo_id(chunk_idx)
        out_root = HF_LEROBOT_HOME / chunk_repo_id

        eff_chunk = chunk_idx + chunk_index_offset
        print(
            f"\n[Chunk {chunk_idx+1}/{n_chunks} -> _chunk{eff_chunk:03d}] "
            f"episodes [{chunk_global_begin}, {chunk_global_end})"
        )
        print(f"repo_id: {chunk_repo_id}")
        if args.overwrite and out_root.exists():
            print(f"[overwrite] 删除已有输出目录: {out_root}")
            shutil.rmtree(out_root)

        dataset = LeRobotDataset.create(
            repo_id=chunk_repo_id,
            fps=args.fps,
            robot_type="single_arm" if args.single_arm else "bimanual",
            features={
                **{feat_key: {"dtype": "image", "shape": img_size, "names": ["height", "width", "channel"]}
                   for _, feat_key in IMAGE_KEYS},
                "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": ["observation.state"]},
                "actions": {"dtype": "float32", "shape": (action_dim,), "names": ["actions"]},
            },
            use_videos=False,
            image_writer_threads=max(1, args.image_writer_threads),
            image_writer_processes=max(1, args.image_writer_processes),
        )

        chunk_frames = 0
        chunk_fail_count = 0
        for local_ep_idx, plan_episode in enumerate(tqdm(chunk_plan, desc=f"Converting chunk {chunk_idx+1}/{n_chunks}")):
            global_ep_idx = chunk_global_begin + local_ep_idx
            try:
                episode_data = load_episode_from_raw(
                    plan_episode=plan_episode,
                    demos_path=demos_path,
                    visual_out_res=visual_out_res,
                    tactile_out_res=tactile_out_res,
                    visual_input_res=visual_input_res,
                    tactile_input_res=tactile_input_res,
                    use_mask=use_mask,
                    use_inpaint_tag=use_inpaint_tag,
                    use_tactile_img=use_tactile_img,
                    tag_scale=tag_scale,
                    fisheye_mask_params=fisheye_mask_params,
                )
            except Exception as e:
                chunk_fail_count += 1
                # 只打印前几个完整堆栈，避免日志过大
                print(f"\n警告: 跳过 episode {global_ep_idx}: {repr(e)} (fail #{chunk_fail_count})")
                if chunk_fail_count <= 5:
                    print(traceback.format_exc())
                continue

            frames = build_lerobot_frames(
                episode_data=episode_data,
                num_robots=num_robots,
                state_dim=state_dim,
                action_dim=action_dim,
                language_instruction=language_instruction,
                smooth_sigma=args.smooth_sigma,
                no_state=args.no_state,
                img_size=img_size,
            )

            for f in frames:
                dataset.add_frame(f)
            dataset.save_episode()
            n_frames = len(frames)
            del episode_data, frames
            gc.collect()
            chunk_frames += n_frames

        print(f"[Chunk {chunk_idx+1}/{n_chunks}] 完成: {len(chunk_plan)} episodes, {chunk_frames} frames")
        print(f"保存位置: {dataset.root}")
        chunk_roots.append(str(dataset.root))
        total_episodes_all += len(chunk_plan)
        total_frames_all += chunk_frames
        total_fail_count += chunk_fail_count

    print(f"\n{'='*60}")
    print(f"转换完成: {total_episodes_all} episodes, {total_frames_all} frames")
    print(f"分段数量: {n_chunks}, 失败 episodes: {total_fail_count}")
    if n_chunks > 1:
        print("已生成分段 repo，后续可用 merge_lerobot_repos.py 进行合并：")
        for p in chunk_roots:
            print(f"  - {p}")
    else:
        print(f"保存位置: {chunk_roots[0]}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()