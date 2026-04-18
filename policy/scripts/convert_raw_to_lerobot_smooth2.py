#!/usr/bin/env python3
"""
将采集的原始数据（Raw Data）直接转换为 LeRobot 格式
省去中间生成 .zarr.zip 的步骤，一步到位完成转换

流程: Raw Data (demos + dataset_plan.pkl) → LeRobot 格式
替代原流程: Raw Data → 08_generate_replay_buffer → .zarr.zip → convert_zarr_to_lerobot_smooth → LeRobot

分段转换后合并：见 policy/scripts/run_convert_chunks.sh 与 policy/scripts/merge_lerobot_repos.py

=== 内存优化版 ===
核心改动：图像不再整体加载到内存，改为逐帧懒加载（lazy loading）。
每个 episode 只在内存中保留：
  - 机器人状态数组（几十 KB）
  - 图像文件路径列表 + 预处理元数据（几 KB）
实际图像像素仅在 add_frame 时按需读取、处理、写入后立即释放。
"""

import argparse
import gc
import shutil
import sys
import os
import re
import csv
import pickle
import time
from pathlib import Path
from collections import defaultdict
from typing import Optional, Callable
import traceback

import numpy as np
import cv2
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d


# ============================================================================
# 内存监控与 ImageWriter 排空工具
# ============================================================================
def _get_rss_mb() -> float:
    """读取当前进程 RSS（常驻内存），单位 MB。"""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def _drain_image_writer(dataset, timeout: float = 120.0):
    """
    等待 LeRobot 内部 ImageWriter 的异步队列排空。
    使用运行时自省（introspection）兼容不同版本的 LeRobot。
    """
    # 尝试找到 image_writer 对象
    writer = None
    for attr in ("image_writer", "_image_writer"):
        w = getattr(dataset, attr, None)
        if w is not None:
            writer = w
            break
    if writer is None:
        return

    # 策略 1：如果有 wait_until_done / stop 方法
    for method_name in ("wait_until_done",):
        method = getattr(writer, method_name, None)
        if callable(method):
            try:
                method()
                return
            except Exception:
                pass

    # 策略 2：找到内部的 queue 对象并等待其排空
    queue = None
    for attr in ("queue", "_queue", "image_queue", "_image_queue"):
        q = getattr(writer, attr, None)
        if q is not None and hasattr(q, "qsize"):
            queue = q
            break

    if queue is not None:
        start = time.time()
        while True:
            try:
                sz = queue.qsize()
            except Exception:
                break
            if sz <= 0:
                break
            if time.time() - start > timeout:
                print(f"  [drain] 超时 ({timeout:.0f}s)，队列剩余 {sz} 项")
                break
            time.sleep(0.05)
        return

    # 策略 3：找到 ThreadPoolExecutor / futures 并等待
    for attr in ("_executor", "executor", "_pool", "pool"):
        executor = getattr(writer, attr, None)
        if executor is not None and hasattr(executor, "shutdown"):
            # 不能真的 shutdown，只是等现有任务完成
            # 如果有 _work_queue，监控它
            wq = getattr(executor, "_work_queue", None)
            if wq is not None and hasattr(wq, "qsize"):
                start = time.time()
                while wq.qsize() > 0 and (time.time() - start) < timeout:
                    time.sleep(0.05)
            else:
                time.sleep(0.5)
            return

    # 策略 4：兜底 — 等一小会儿让后台线程追上
    time.sleep(0.3)

# 路径设置
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from utils.pose_util import pose_to_mat, mat_to_pose
from utils.config_utils import get_mandatory_config

# 尝试导入 training config（用于获取 state_dim, action_dim）
try:
    from openpi.training import config as training_config
    HAS_TRAINING_CONFIG = True
except ImportError:
    HAS_TRAINING_CONFIG = False

_DEFAULT_SINGLE_ARM = False
_DEFAULT_IMAGE_WRITER_THREADS = 1
_DEFAULT_IMAGE_WRITER_PROCESSES = 0
if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_CONFIG"):
    _dcc = training_config.DATA_CONVERT_CONFIG
    _DEFAULT_SINGLE_ARM = bool(_dcc.single_arm)
    _DEFAULT_IMAGE_WRITER_THREADS = int(_dcc.image_writer_threads)
    _DEFAULT_IMAGE_WRITER_PROCESSES = int(_dcc.image_writer_processes)

from utils.cv_util import (
    get_fisheye_image_transform,
    get_tactile_image_transform,
    inpaint_tag,
    draw_fisheye_mask,
)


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


# ============================================================================
# 懒加载图像源：只存元数据，按帧号读取单帧
# ============================================================================
class LazyImageSource:
    """
    存储单个相机通道的元数据（文件列表、变换函数、tag 检测等），
    按需读取并处理单帧图像，避免将整条 episode 的图像全部加载到内存。
    """

    def __init__(
        self,
        frame_files: list,
        video_start: int,
        resize_tf: Callable,
        is_visual: bool,
        use_inpaint_tag: bool,
        tag_detection_results: Optional[list],
        tag_scale: float,
        use_mask: bool,
        fisheye_mask_params: Optional[dict],
        fallback_shape: tuple,
    ):
        self.frame_files = frame_files
        self.video_start = video_start
        self.resize_tf = resize_tf
        self.is_visual = is_visual
        self.use_inpaint_tag = use_inpaint_tag
        self.tag_detection_results = tag_detection_results
        self.tag_scale = tag_scale
        self.use_mask = use_mask
        self.fisheye_mask_params = fisheye_mask_params
        self.fallback_shape = fallback_shape
        # 用于跨帧持续追踪已检测到的 aruco tag 角点
        self.last_detected_corners: dict = {}

    def load_frame(self, local_idx: int) -> np.ndarray:
        """读取并处理第 local_idx 帧（0-based within episode），返回 RGB uint8"""
        if local_idx >= len(self.frame_files):
            return np.zeros(self.fallback_shape, dtype=np.uint8)

        img_bgr = cv2.imread(str(self.frame_files[local_idx]))
        if img_bgr is None:
            return np.zeros(self.fallback_shape, dtype=np.uint8)
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.is_visual:
            frame_idx = self.video_start + local_idx
            if (
                self.use_inpaint_tag
                and self.tag_detection_results is not None
                and frame_idx < len(self.tag_detection_results)
            ):
                this_det = self.tag_detection_results[frame_idx]
                current_frame_corners = []
                if "tag_dict" in this_det and this_det["tag_dict"]:
                    for tag_id, tag_info in this_det["tag_dict"].items():
                        if "corners" in tag_info:
                            corners = tag_info["corners"]
                            current_frame_corners.append(corners)
                            self.last_detected_corners[tag_id] = corners
                for tag_id, cached_corners in self.last_detected_corners.items():
                    tag_detected_in_current = tag_id in this_det.get("tag_dict", {})
                    if not tag_detected_in_current:
                        import random
                        jittered_corners = [
                            [c[0] + random.uniform(-2, 2), c[1] + random.uniform(-2, 2)]
                            for c in cached_corners
                        ]
                        current_frame_corners.append(jittered_corners)
                for corners in current_frame_corners:
                    img = inpaint_tag(img, corners=corners, tag_scale=self.tag_scale)

            if self.use_mask and self.fisheye_mask_params:
                radius = get_mandatory_config(
                    self.fisheye_mask_params, "radius", "convert_raw_to_lerobot"
                )
                center = self.fisheye_mask_params.get("center")
                fill_color = get_mandatory_config(
                    self.fisheye_mask_params, "fill_color", "convert_raw_to_lerobot"
                )
                img = draw_fisheye_mask(img, radius=radius, center=center, fill_color=fill_color)

        img = self.resize_tf(img)
        return img


# ============================================================================
# 从原始数据加载单个 Episode（内存优化版）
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
    从原始数据加载一个 episode 的数据。

    **内存优化**：机器人状态（浮点数组，很小）直接加载到内存；
    图像通道仅返回 LazyImageSource 对象（存文件路径 + 元数据），
    实际像素在后续 build_lerobot_frame_at() 中按需读取。
    """
    grippers = plan_episode["grippers"]
    cameras = plan_episode["cameras"]

    video_start, video_end = cameras[0]["video_start_end"]
    n_frames = video_end - video_start

    episode_data = {"_n_frames": n_frames}

    # ----- 机器人状态（内存占用极小，直接加载） -----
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

    # ----- 图像：只构建懒加载源，不读取像素 -----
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

        frame_files = img_files[video_start:video_end]
        if len(frame_files) != n_frames:
            raise ValueError(
                f"Frame count mismatch: expected {n_frames}, got {len(frame_files)} "
                f"for {usage_name} in {video_path}"
            )

        # 确定 resize transform（只读第一帧获取尺寸，然后立即释放）
        img0 = cv2.imread(str(frame_files[0]))
        if img0 is None:
            raise RuntimeError(f"Failed to read {frame_files[0]}")
        actual_iw, actual_ih = img0.shape[1], img0.shape[0]
        del img0  # 立即释放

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

        # 加载 tag detection 结果（pickle，内存很小）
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

        # 存储为 LazyImageSource，不加载实际像素
        episode_data[dataset_name] = LazyImageSource(
            frame_files=frame_files,
            video_start=video_start,
            resize_tf=resize_tf,
            is_visual=("visual" in usage_name),
            use_inpaint_tag=use_inpaint_tag,
            tag_detection_results=tag_detection_results,
            tag_scale=tag_scale,
            use_mask=use_mask,
            fisheye_mask_params=fisheye_mask_params,
            fallback_shape=visual_out_res + (3,),
        )

    return episode_data


# ============================================================================
# 逐帧构建 LeRobot 帧（内存优化版）
# ============================================================================
def iter_lerobot_frames(
    episode_data: dict,
    num_robots: int,
    state_dim: int,
    action_dim: int,
    language_instruction: list,
    smooth_sigma: float,
    no_state: bool,
    img_size: tuple,
):
    """
    生成器：逐帧 yield LeRobot 帧字典。

    机器人状态预计算（平滑等）一次完成（内存开销小），
    图像在每帧 yield 时才从磁盘读取，yield 后即可被 GC 回收。
    """
    ep_len = episode_data["_n_frames"]

    # ----- 预计算位姿平滑（纯浮点数组，内存开销极小） -----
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

    # ----- 逐帧 yield -----
    for t in range(ep_len):
        f = {}
        f["task"] = language_instruction[min(t, len(language_instruction) - 1)]

        # 图像：从 LazyImageSource 按需读取单帧
        for src_key, feat_key in IMAGE_KEYS:
            source = episode_data.get(src_key)
            if source is not None and isinstance(source, LazyImageSource):
                img = source.load_frame(t)
                f[feat_key] = _process_image(img, img_size[0], img_size[1])
            elif source is not None:
                # 兼容：如果仍然是 numpy 数组（不应发生，但安全处理）
                f[feat_key] = _process_image(source[t], img_size[0], img_size[1])
            else:
                f[feat_key] = np.zeros(img_size, dtype=np.uint8)

        # state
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

        # action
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

        yield f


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
        description="原始数据 → LeRobot 格式（跳过 zarr.zip 中间步骤）[内存优化版]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ---- Task / output ----
    parser.add_argument("--task_name", type=str, required=True, help="任务名称（对应 data/{task_name}/）")
    parser.add_argument("--output_repo_id", type=str, default=None, help="输出 repo_id，默认 chaoyi/{task_name}")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若 LeRobot 输出目录已存在则先删除（默认 ~/.cache/huggingface/lerobot/<repo_id>）",
    )
    # ---- Conversion settings ----
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--language_instruction", type=str, nargs="+", default=None)
    parser.add_argument(
        "--single_arm",
        action=argparse.BooleanOptionalAction,
        default=_DEFAULT_SINGLE_ARM,
        help="单臂模式（默认与 DATA_CONVERT_CONFIG.single_arm 一致；可用 --no-single_arm 强制双臂）",
    )
    parser.add_argument("--smooth_sigma", type=float, default=1.0)
    parser.add_argument(
        "--no_state",
        action="store_true",
        default=False,
        help="no_state模式（默认False：保留完整state)",
    )
    parser.add_argument("--state_dim", type=int, default=None, help="覆盖 state_dim")
    parser.add_argument("--action_dim", type=int, default=None, help="覆盖 action_dim")
    # ---- Image processing (masking / inpainting) ----
    parser.add_argument("--use_tactile_img", action="store_true", default=False)
    parser.add_argument("--use_mask", action="store_true", default=False)
    parser.add_argument("--fisheye_radius", type=int, default=390)
    parser.add_argument("--fisheye_center", type=int, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--fisheye_fill_color", type=int, nargs=3, default=[0, 0, 0], metavar=("R", "G", "B"))
    parser.add_argument("--use_inpaint_tag", action="store_true", default=False)
    parser.add_argument("--tag_scale", type=float, default=1.3)
    parser.add_argument(
        "--image_writer_threads",
        type=int,
        default=_DEFAULT_IMAGE_WRITER_THREADS,
        help="LeRobot 图像写入线程数（过大易 OOM / exit -9）",
    )
    parser.add_argument(
        "--image_writer_processes",
        type=int,
        default=0,
        help="LeRobot 图像写入子进程数。设为 0 避免子进程序列化内存翻倍（推荐）",
    )
    parser.add_argument(
        "--mem_limit_mb",
        type=int,
        default=20000,
        help="RSS 内存阈值 (MB)，超过时暂停等待 image writer 排空。设 0 禁用。默认 20000 (~20GB)",
    )
    parser.add_argument(
        "--episode_begin",
        type=int,
        default=0,
        help="只转换 plan 中 [begin, end) 区间；用于分段跑，每段用不同 --output_repo_id",
    )
    parser.add_argument(
        "--episode_end",
        type=int,
        default=None,
        help="与 episode_begin 搭配，end 为开区间；省略则到全集末尾",
    )
    args = parser.parse_args()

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
    # 释放完整 plan，只保留需要的切片
    del plan_full
    gc.collect()
    print(f"加载 dataset_plan: 全集 {n_full} 集，本段 [{begin}, {end}) 共 {len(plan)} 集")

    # 图像分辨率
    visual_out_res = (224, 224)
    tactile_out_res = (224, 224)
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

    visual_input_res = visual_out_res
    tactile_input_res = tactile_out_res

    output_repo_id = args.output_repo_id or f"chaoyi/{task_name}"
    if args.language_instruction is not None:
        language_instruction = args.language_instruction
    else:
        if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_PROMPT"):
            language_instruction = list(training_config.DATA_CONVERT_PROMPT)
        else:
            language_instruction = ["perform manipulation task"]

    first_episode = plan[0]
    n_grippers = len(first_episode["grippers"])
    n_cameras = len(first_episode["cameras"])
    if args.single_arm:
        num_robots, num_cameras = 1, 1
    else:
        num_robots, num_cameras = n_grippers, n_cameras

    auto_state_dim, auto_action_dim = _compute_state_action_dims(num_robots, args.no_state)
    if args.state_dim is not None and args.action_dim is not None:
        state_dim, action_dim = args.state_dim, args.action_dim
    else:
        state_dim, action_dim = auto_state_dim, auto_action_dim
        if args.state_dim is not None:
            state_dim = args.state_dim
        if args.action_dim is not None:
            action_dim = args.action_dim

    img_size = (224, 224, 3)

    print(f"\n{'='*60}")
    print(f"原始数据 → LeRobot 直接转换 [内存优化版]")
    print(f"输入: {input_path}")
    print(f"输出: {output_repo_id}")
    if begin > 0 or end < n_full:
        print("[分段] 每段须使用不同 --output_repo_id；全部跑完后用 merge_lerobot_repos.py 合并。")
    print(f"Episodes (本段): {len(plan)}, Robots: {num_robots}, Cameras: {num_cameras}")
    print(f"state_dim={state_dim}, action_dim={action_dim}")
    print(
        f"image_writer_threads={args.image_writer_threads}, "
        f"image_writer_processes={args.image_writer_processes}, "
        f"mem_limit_mb={args.mem_limit_mb}"
    )
    print(f"{'='*60}\n")

    out_root = HF_LEROBOT_HOME / output_repo_id
    if args.overwrite and out_root.exists():
        print(f"[overwrite] 删除已有输出目录: {out_root}")
        shutil.rmtree(out_root)

    dataset = LeRobotDataset.create(
        repo_id=output_repo_id,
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
        image_writer_processes=args.image_writer_processes,  # 允许 0，避免子进程序列化开销
    )

    total_frames = 0
    fail_count = 0
    mem_warn_threshold = args.mem_limit_mb  # RSS 阈值 (MB)，超过时暂停等待写盘
    for ep_idx, plan_episode in enumerate(tqdm(plan, desc="Converting")):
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
            fail_count += 1
            print(f"\n警告: 跳过 episode {ep_idx}: {repr(e)} (fail #{fail_count})")
            if fail_count <= 5:
                print(traceback.format_exc())
            continue

        # ★ 核心优化：逐帧生成、写入、释放 ★
        n_frames = 0
        for frame in iter_lerobot_frames(
            episode_data=episode_data,
            num_robots=num_robots,
            state_dim=state_dim,
            action_dim=action_dim,
            language_instruction=language_instruction,
            smooth_sigma=args.smooth_sigma,
            no_state=args.no_state,
            img_size=img_size,
        ):
            dataset.add_frame(frame)
            n_frames += 1

            # 每 50 帧检查一次内存压力；如果 RSS 过高，暂停让 image writer 追上
            if mem_warn_threshold > 0 and n_frames % 50 == 0:
                rss = _get_rss_mb()
                if rss > mem_warn_threshold:
                    tqdm.write(
                        f"  [mem] RSS={rss:.0f} MB > {mem_warn_threshold} MB，"
                        f"暂停等待 image writer 排空..."
                    )
                    _drain_image_writer(dataset, timeout=60.0)
                    gc.collect()

        dataset.save_episode()

        # ★ 每个 episode 结束后排空 image writer 队列 ★
        _drain_image_writer(dataset, timeout=120.0)

        total_frames += n_frames

        # 释放本 episode 的所有数据
        del episode_data
        gc.collect()

        # 每 10 个 episode 打印一次内存状态
        if (ep_idx + 1) % 10 == 0:
            rss = _get_rss_mb()
            tqdm.write(f"  [进度] episode {ep_idx + 1}/{len(plan)}, RSS={rss:.0f} MB, 累计帧={total_frames}")

    print(f"\n{'='*60}")
    print(f"转换完成: {len(plan)} episodes, {total_frames} frames")
    print(f"保存位置: {dataset.root}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()