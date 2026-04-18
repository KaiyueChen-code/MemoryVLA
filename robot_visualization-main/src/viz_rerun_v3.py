#!/usr/bin/env python3
"""
Rerun-based robot teleoperation data visualization (LeRobot v3.0 format).

Same viewer as viz_rerun.py, but loads data via ``lerobot.LeRobotDataset`` (chunked
parquet under data/, meta/episodes/, etc.). Requires ``lerobot>=0.5`` with v3 support.
Uses NumPy + OpenCV (``cv2.Rodrigues``) for rotations — **no scipy** dependency.

Usage (run from any directory):
    python /path/to/src/viz_rerun_v3.py /path/to/lerobot_v3_dataset
    python /path/to/src/viz_rerun_v3.py /path/to/dataset --episode 0
    python /path/to/src/viz_rerun_v3.py /path/to/dataset --save output.rrd

For v2.1 datasets (episode_*.parquet layout), use ``viz_rerun.py`` instead.
"""

import sys
import os
from io import BytesIO
import numpy as np
import cv2
import rerun as rr
import rerun.blueprint as rrb

# ── project imports ──────────────────────────────────────────────────────────
_SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SRC)

# ── constants ─────────────────────────────────────────────────────────────────
ROBOT_IDS = [0, 1]
ROBOT_COLORS = {0: [220, 60, 60], 1: [60, 220, 60]}  # red / green


# ── rotation helpers (numpy + OpenCV only; no scipy — works in minimal .venv-lr-merge) ─
def _rot_y_deg_matrix(angle_deg: float) -> np.ndarray:
    """Right-handed rotation about +Y, degrees → 3×3."""
    t = np.deg2rad(angle_deg)
    c, s = float(np.cos(t)), float(np.sin(t))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _mat3_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """3×3 rotation matrix → unit quaternion (x, y, z, w) for Rerun."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(R))
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([x, y, z, w], dtype=np.float64)
    n = np.linalg.norm(q)
    return (q / n) if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


# ── mesh loading ──────────────────────────────────────────────────────────────
def _trimesh_vertex_normals_safe(mesh):
    """
    trimesh's weighted vertex normals use scipy.sparse when available; without scipy,
    accessing .vertex_normals still triggers that path and prints noisy tracebacks.
    If scipy is missing, return None (Rerun Mesh3D still renders without per-vertex normals).
    """
    try:
        import scipy  # noqa: F401
    except ImportError:
        return None
    try:
        return mesh.vertex_normals.astype(np.float32)
    except Exception:
        return None


def _load_trimesh(path, scale=1.0, extra_transform=None):
    """Load an STL file via trimesh, returning vertex/face/normal arrays."""
    import trimesh
    mesh = trimesh.load(path)
    if scale != 1.0:
        mesh.apply_scale(scale)
    if extra_transform is not None:
        mesh.apply_transform(extra_transform)
    return {
        "vertices": mesh.vertices.astype(np.float32),
        "faces":    mesh.faces.astype(np.int32),
        "normals":  _trimesh_vertex_normals_safe(mesh),
    }


def load_static_meshes():
    """
    Load gripper and controller STL files once.
    Returns a dict with keys:
      gripper_left, gripper_right, controller_left, controller_right
    """
    try:
        import trimesh  # noqa: F401
    except ImportError:
        print(
            "[viz_rerun_v3] Optional: `pip install trimesh` for gripper/controller STL meshes "
            "(listed in robot_visualization-main/requirements.txt)."
        )
        return {}

    meshes = {}

    # ── gripper ───────────────────────────────────────────────────────────────
    gripper_path = os.path.join(_SRC, "meshes", "夹爪.STL")
    if os.path.exists(gripper_path):
        try:
            import trimesh
            base = trimesh.load(gripper_path)
            base.apply_scale(0.001)                                   # mm → m
            center = (base.bounds[0] + base.bounds[1]) / 2
            base.apply_translation(-center)
            rot = np.eye(4)
            rot[:3, :3] = _rot_y_deg_matrix(180.0)
            base.apply_transform(rot)

            # left finger
            meshes["gripper_left"] = {
                "vertices": base.vertices.astype(np.float32),
                "faces":    base.faces.astype(np.int32),
                "normals":  _trimesh_vertex_normals_safe(base),
            }

            # right finger  – mirror across Y axis
            right = base.copy()
            mirror = np.eye(4); mirror[1, 1] = -1
            right.apply_transform(mirror)
            meshes["gripper_right"] = {
                "vertices": right.vertices.astype(np.float32),
                "faces":    right.faces.astype(np.int32),
                "normals":  _trimesh_vertex_normals_safe(right),
            }
        except Exception as e:
            print(f"Warning: could not load gripper STL: {e}")

    # ── controllers ───────────────────────────────────────────────────────────
    for side, fname in [
        ("left",  "Oculus_Meta_Quest_Touch_Plus_Controller_Left.stl"),
        ("right", "Oculus_Meta_Quest_Touch_Plus_Controller_Right.stl"),
    ]:
        fpath = os.path.join(_SRC, "meshes", fname)
        if os.path.exists(fpath):
            try:
                meshes[f"controller_{side}"] = _load_trimesh(fpath, scale=0.0015)
            except Exception as e:
                print(f"Warning: could not load controller mesh ({side}): {e}")

    return meshes


# ── static scene logging ──────────────────────────────────────────────────────
def log_static_geometry(meshes):
    """Log world frame, axes, and mesh geometries that never change shape."""

    # world coordinate convention: Z-up, right-hand
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    for r in ROBOT_IDS:
        # EEF coordinate axes (3 arrows in local EEF frame, inherit EEF transform)
        rr.log(
            f"world/robot{r}/eef/axes",
            rr.Arrows3D(
                vectors=np.eye(3, dtype=np.float32) * 0.05,
                origins=np.zeros((3, 3), dtype=np.float32),
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            ),
            static=True,
        )

        # Controller mesh – geometry is static; only its parent EEF transform moves
        ctrl_key = f"controller_{'left' if r == 1 else 'right'}"
        if ctrl_key in meshes:
            m = meshes[ctrl_key]
            n = len(m["vertices"])
            ctrl_rot_quat = _mat3_to_quat_xyzw(_rot_y_deg_matrix(90.0))  # xyzw
            rr.log(
                f"world/robot{r}/eef/controller",
                rr.Transform3D(
                    translation=[0, 0, 0.05],
                    quaternion=rr.Quaternion(xyzw=ctrl_rot_quat),
                ),
                static=True,
            )
            rr.log(
                f"world/robot{r}/eef/controller/mesh",
                rr.Mesh3D(
                    vertex_positions=m["vertices"],
                    triangle_indices=m["faces"],
                    vertex_normals=m.get("normals"),
                    vertex_colors=np.full((n, 3), [100, 100, 200], dtype=np.uint8),
                ),
                static=True,
            )

        # Gripper finger meshes – shape is constant, only transforms change per frame
        for side in ("left", "right"):
            key = f"gripper_{side}"
            if key in meshes:
                m = meshes[key]
                n = len(m["vertices"])
                rr.log(
                    f"world/robot{r}/eef/gripper/{side}/mesh",
                    rr.Mesh3D(
                        vertex_positions=m["vertices"],
                        triangle_indices=m["faces"],
                        vertex_normals=m.get("normals"),
                        vertex_colors=np.full((n, 3), [180, 180, 180], dtype=np.uint8),
                    ),
                    static=True,
                )

            # Tactile sensor marker (small disc at gripper tip)
            sensor_color = [0, 220, 0] if side == "left" else [220, 0, 0]
            rr.log(
                f"world/robot{r}/eef/gripper/{side}/sensor",
                rr.Points3D(positions=[[0, 0, 0]], colors=[sensor_color], radii=[0.012]),
                static=True,
            )


# ── LeRobot parquet loader ────────────────────────────────────────────────────
def _pose6_to_mat(pose6):
    """6-dim pose (pos + rotvec) → 4×4 transform matrix (cv2.Rodrigues, no scipy)."""
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = pose6[:3]
    rvec = np.asarray(pose6[3:6], dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    T[:3, :3] = R.astype(np.float32)
    return T


def _normalize_image_bytes(b):
    """HF Image struct may store binary as bytes, memoryview, or numpy uint8 vector."""
    if b is None:
        return None
    if isinstance(b, (bytes, bytearray)):
        return bytes(b)
    if isinstance(b, memoryview):
        return b.tobytes()
    if isinstance(b, np.ndarray):
        if b.dtype == np.uint8 and b.ndim == 1:
            return b.tobytes()
        return None
    try:
        return bytes(b)
    except Exception:
        return None


def _decode_image_cell(cell, dataset_root=None):
    """Decode LeRobot Image column: struct {bytes, path}, PyArrow scalar, PIL, or ndarray."""
    import cv2

    try:
        from PIL import Image as PILImage
    except ImportError:
        PILImage = None

    try:
        import pandas as pd
    except ImportError:
        pd = None

    if cell is None:
        return None
    if pd is not None and pd.isna(cell):
        return None

    # PyArrow StructScalar → dict
    if hasattr(cell, "as_py") and callable(getattr(cell, "as_py", None)):
        try:
            cell = cell.as_py()
        except Exception:
            pass

    # HuggingFace / datasets Image dict may use "array" for decoded pixels (see viz_vb_data.decode_image)
    if isinstance(cell, dict):
        if cell.get("array") is not None:
            cell = cell["array"]

    # Raw array (already decoded table)
    if isinstance(cell, np.ndarray):
        arr = cell
        if arr.size == 0:
            return None
        if arr.dtype in (np.float32, np.float64):
            mx = float(np.nanmax(arr)) if arr.size else 0.0
            if mx <= 1.0 + 1e-5:
                arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim == 3 and arr.shape[2] == 1:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return np.ascontiguousarray(arr[:, :, :3])
        if arr.ndim == 3 and arr.shape[2] >= 3:
            return np.ascontiguousarray(arr[:, :, :3])
        # CHW layout (e.g. torch-style), rare in parquet but cheap to fix
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[1]:
            arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[2] == 1:
                return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
            return np.ascontiguousarray(arr[:, :, :3])

    # HuggingFace Image dict: {bytes, path}
    if isinstance(cell, dict):
        raw_b = _normalize_image_bytes(cell.get("bytes"))
        path = cell.get("path")

        if raw_b and len(raw_b) > 0:
            if PILImage is not None:
                try:
                    pil = PILImage.open(BytesIO(raw_b)).convert("RGB")
                    return np.asarray(pil, dtype=np.uint8)
                except Exception:
                    pass
            buf = np.frombuffer(raw_b, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    return None
                return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Bytes missing (e.g. only path) — try file; LeRobot may use paths relative to dataset root
        if path and dataset_root:
            path = os.fspath(path)
            abs_path = path if os.path.isabs(path) else os.path.join(dataset_root, path)
            if os.path.isfile(abs_path):
                if PILImage is not None:
                    try:
                        pil = PILImage.open(abs_path).convert("RGB")
                        return np.asarray(pil, dtype=np.uint8)
                    except Exception:
                        pass
                im = cv2.imread(abs_path)
                if im is not None:
                    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

        return None

    # Raw JPEG bytes column (rare)
    rb = _normalize_image_bytes(cell)
    if rb and len(rb) > 0:
        if PILImage is not None:
            try:
                pil = PILImage.open(BytesIO(rb)).convert("RGB")
                return np.asarray(pil, dtype=np.uint8)
            except Exception:
                pass
        buf = np.frombuffer(rb, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                return None
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    return None


def _summarize_image_streams(data, available_img, n_pose):
    """Print per-sensor frame counts and brightness hint (helps debug empty/black tactile panels)."""
    parts = []
    for col, (robot_key, sensor_key) in sorted(available_img.items(), key=lambda x: (x[1][0], x[0])):
        imgs = data[robot_key].get(sensor_key, [])
        n = len(imgs)
        n_ok = sum(1 for im in imgs if im is not None)
        label = f"{robot_key}/{sensor_key}"
        if n_ok == 0:
            parts.append(f"{label}:{n_ok}/{n}")
            continue
        first = next(im for im in imgs if im is not None)
        mean = float(np.mean(first)) if first is not None and first.size else 0.0
        parts.append(f"{label}:{n_ok}/{n} mean={mean:.1f}")
    print(f"    images  (ok/total vs poses={n_pose}): " + " | ".join(parts))


def _maybe_print_tactile_placeholder_note(data, available_img):
    """If every tactile stream is uint8 all-zeros, explain that parquet has placeholders, not a viewer bug."""
    tactile_streams = [
        (rk, sk)
        for _c, (rk, sk) in available_img.items()
        if sk in ("left_tactile", "right_tactile")
    ]
    if not tactile_streams:
        return
    for rk, sk in tactile_streams:
        imgs = [im for im in data[rk][sk] if im is not None]
        if not imgs:
            return
        sample = imgs[: min(48, len(imgs))]
        mx = max(float(np.max(im)) for im in sample)
        if mx >= 2.0:
            return
    print(
        "    [NOTE] 本集触觉图像在 parquet 中全为零（占位），并非 Rerun 未显示。"
        "请用 --use_tactile_img 重新转换并确保原始触觉图片目录存在，或重新采集含触觉的数据。"
    )


def _tactile_rgb_for_display(im):
    """
    Parquet often stores tactile as np.zeros when no tactile was embedded; pure black is hard to see in Rerun.
    Map all-zero frames to a flat dark gray (no on-screen text — avoids English/cv2 中文问题).
    """
    im = np.ascontiguousarray(im, dtype=np.uint8)
    if im.size == 0:
        return im
    if float(im.max()) >= 2.0:
        return im
    h, w = im.shape[:2]
    return np.full((h, w, 3), 52, dtype=np.uint8)


def _lerobot_v3_visual_to_rgb(x, dataset_root=None):
    """Convert LeRobot v3 ``__getitem__`` image field to H×W×3 uint8 RGB."""
    import torch

    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu()
        if t.ndim == 3 and t.shape[0] <= 4 and t.shape[0] < min(t.shape[1], t.shape[2]):
            if t.dtype.is_floating_point:
                mx = float(t.max()) if t.numel() else 0.0
                t = (t * 255.0 if mx <= 1.0 + 1e-5 else t).clamp(0, 255).to(torch.uint8)
            else:
                t = t.to(torch.uint8)
            t = t.permute(1, 2, 0)
        arr = np.ascontiguousarray(t.numpy())
        if arr.ndim == 2:
            import cv2

            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.shape[2] == 1:
            import cv2

            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
        if arr.shape[2] >= 3:
            return np.ascontiguousarray(arr[:, :, :3])
        return arr
    try:
        from PIL import Image as PILImage

        if isinstance(x, PILImage.Image):
            return np.asarray(x.convert("RGB"), dtype=np.uint8)
    except ImportError:
        pass
    return _decode_image_cell(x, dataset_root=dataset_root)


def load_lerobot_episode(dataset_path, episode_idx, *, print_tactile_zero_note=True):
    """
    Load one episode from a LeRobot v3.0 dataset (via ``lerobot.LeRobotDataset``).

    Returns the same structure as the v2.1 loader for ``log_frame()`` compatibility.
    """
    import json

    try:
        import torch
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:
        raise ImportError(
            "viz_rerun_v3 requires package 'lerobot' (>=0.5) with v3 dataset support. "
            "Example: pip install 'lerobot>=0.5.0' or activate .venv-lr-merge."
        ) from e

    info_path = os.path.join(dataset_path, "meta", "info.json")
    with open(info_path) as f:
        info = json.load(f)
    ver = str(info.get("codebase_version", ""))
    if not ver.startswith("v3"):
        raise ValueError(
            f"Dataset codebase_version is {ver!r} (expected v3.x). "
            "Use viz_rerun.py for v2.1 (episode_*.parquet layout)."
        )

    features = info.get("features", {})
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    n_eps = int(info.get("total_episodes", 0))
    if episode_idx < 0 or episode_idx >= n_eps:
        raise IndexError(f"episode_idx={episode_idx} out of range [0, {n_eps})")

    ds = LeRobotDataset(
        repo_id="local/viz_rerun_v3",
        root=dataset_path,
        episodes=[episode_idx],
        delta_timestamps=None,
        download_videos=len(video_keys) > 0,
    )

    data = {
        f"robot{r}": {
            "poses": [],
            "gripper": [],
            "visual": [],
            "left_tactile": [],
            "right_tactile": [],
            "left_pc": [],
            "right_pc": [],
        }
        for r in ROBOT_IDS
    }

    img_cols = {
        "observation.images.camera0": ("robot0", "visual"),
        "observation.images.camera1": ("robot1", "visual"),
        "observation.images.tactile_left_0": ("robot0", "left_tactile"),
        "observation.images.tactile_right_0": ("robot0", "right_tactile"),
        "observation.images.tactile_left_1": ("robot1", "left_tactile"),
        "observation.images.tactile_right_1": ("robot1", "right_tactile"),
    }
    available_img = {c: k for c, k in img_cols.items() if c in features}

    n_frames = len(ds)
    for i in range(n_frames):
        item = ds[i]
        state = item["observation.state"]
        if isinstance(state, torch.Tensor):
            state = state.detach().cpu().numpy().astype(np.float32).reshape(-1)
        else:
            state = np.asarray(state, dtype=np.float32).reshape(-1)

        robot0_mat = _pose6_to_mat(state[0:6])
        robot0_grip = float(state[6]) if state.shape[0] >= 7 else 0.0
        data["robot0"]["poses"].append(robot0_mat)
        data["robot0"]["gripper"].append(robot0_grip)

        if state.shape[0] >= 20:
            rel_0to1_mat = _pose6_to_mat(state[14:20])
            robot1_mat = robot0_mat @ np.linalg.inv(rel_0to1_mat)
            robot1_grip = float(state[13])
            data["robot1"]["poses"].append(robot1_mat)
            data["robot1"]["gripper"].append(robot1_grip)

        for col, (robot_key, sensor_key) in available_img.items():
            raw = item.get(col)
            img = _lerobot_v3_visual_to_rgb(raw, dataset_root=dataset_path)
            data[robot_key][sensor_key].append(img)

    n_pose = len(data["robot0"]["poses"])
    for col, (robot_key, sensor_key) in available_img.items():
        if sensor_key not in ("left_tactile", "right_tactile"):
            continue
        n_ok = sum(1 for im in data[robot_key][sensor_key] if im is not None)
        if n_pose > 0 and n_ok == 0:
            print(
                f"[WARN] Decoded 0 frames for {col} (poses={n_pose}). "
                "Check image dtype in meta/features."
            )
            break

    _summarize_image_streams(data, available_img, n_pose)
    if print_tactile_zero_note:
        _maybe_print_tactile_placeholder_note(data, available_img)

    return data


# ── per-frame logging ─────────────────────────────────────────────────────────
def log_frame(frame_idx, data, trajectories, global_frame):
    """Log one timestep of robot data to Rerun."""
    rr.set_time("frame", sequence=global_frame)

    for r in ROBOT_IDS:
        prefix = f"robot{r}"
        color  = ROBOT_COLORS[r]

        # ── EEF pose ──────────────────────────────────────────────────────────
        poses = data[prefix].get("poses", [])
        if poses and frame_idx < len(poses):
            T      = poses[frame_idx]
            pos    = T[:3, 3]
            quat   = _mat3_to_quat_xyzw(T[:3, :3])  # xyzw

            trajectories[r].append(pos.copy())

            rr.log(
                f"world/robot{r}/eef",
                rr.Transform3D(
                    translation=pos,
                    quaternion=rr.Quaternion(xyzw=quat),
                ),
            )

            # growing trajectory line
            traj = np.array(trajectories[r], dtype=np.float32)
            rr.log(
                f"world/robot{r}/trajectory",
                rr.LineStrips3D([traj], colors=[color], radii=[0.003]),
            )

            # timeseries channels for EEF position
            rr.log(f"timeseries/robot{r}/eef_x", rr.Scalars(float(pos[0])))
            rr.log(f"timeseries/robot{r}/eef_y", rr.Scalars(float(pos[1])))
            rr.log(f"timeseries/robot{r}/eef_z", rr.Scalars(float(pos[2])))

        # ── gripper width ─────────────────────────────────────────────────────
        gripper_data = data[prefix].get("gripper", [])
        if gripper_data and frame_idx < len(gripper_data):
            grip_width = float(gripper_data[frame_idx])
            rr.log(f"timeseries/robot{r}/gripper_width", rr.Scalars(grip_width))

            # update finger offset transforms (only the translation changes)
            offset = max(grip_width * 0.5, 0.03)
            for side, sign in [("left", -1), ("right", 1)]:
                rr.log(
                    f"world/robot{r}/eef/gripper/{side}",
                    rr.Transform3D(translation=[0.02, sign * offset, -0.04]),
                )

        # ── camera images ─────────────────────────────────────────────────────
        for sensor, cam_path in [
            ("visual",        f"cameras/robot{r}/visual"),
            ("left_tactile",  f"cameras/robot{r}/left_tactile"),
            ("right_tactile", f"cameras/robot{r}/right_tactile"),
        ]:
            imgs = data[prefix].get(sensor, [])
            if imgs and frame_idx < len(imgs):
                im = imgs[frame_idx]
                if im is not None and isinstance(im, np.ndarray) and im.size > 0:
                    if sensor in ("left_tactile", "right_tactile") and not data.get("_viz_raw_tactile"):
                        im = _tactile_rgb_for_display(im)
                    rr.log(cam_path, rr.Image(np.ascontiguousarray(im, dtype=np.uint8)))

        # ── tactile point clouds ──────────────────────────────────────────────
        for pc_key, pc_color in [
            ("left_pc",  [0, 200, 100]),
            ("right_pc", [200, 100, 0]),
        ]:
            pcs = data[prefix].get(pc_key, [])
            if pcs and frame_idx < len(pcs):
                pts = pcs[frame_idx]
                if len(pts) > 0:
                    side = "left" if "left" in pc_key else "right"
                    rr.log(
                        f"world/robot{r}/tactile/{side}",
                        rr.Points3D(
                            positions=pts,
                            colors=np.tile(pc_color, (len(pts), 1)).astype(np.uint8),
                            radii=[0.001],
                        ),
                    )


# ── blueprint ─────────────────────────────────────────────────────────────────
def make_blueprint():
    """Configure the Rerun viewer layout."""
    return rrb.Blueprint(
        rrb.Horizontal(
            # left column: 3D world + timeseries
            rrb.Vertical(
                rrb.Spatial3DView(name="3D World", origin="world"),
                rrb.Horizontal(
                    rrb.TimeSeriesView(name="Robot 0", origin="timeseries/robot0"),
                    # Robot 1 panels remain empty for single-arm datasets.
                    rrb.TimeSeriesView(name="Robot 1", origin="timeseries/robot1"),
                ),
                row_shares=[3, 2],
            ),
            # right column: camera feeds + gripper timeseries
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial2DView(name="R0 Visual",  origin="cameras/robot0/visual"),
                    rrb.Spatial2DView(name="R0 L-Tact",  origin="cameras/robot0/left_tactile"),
                    rrb.Spatial2DView(name="R0 R-Tact",  origin="cameras/robot0/right_tactile"),
                ),
                rrb.Horizontal(
                    rrb.Spatial2DView(name="R1 Visual",  origin="cameras/robot1/visual"),
                    rrb.Spatial2DView(name="R1 L-Tact",  origin="cameras/robot1/left_tactile"),
                    rrb.Spatial2DView(name="R1 R-Tact",  origin="cameras/robot1/right_tactile"),
                ),
                rrb.TimeSeriesView(name="Gripper Widths", origin="timeseries"),
                row_shares=[2, 2, 1],
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


# ── episode selection helper ──────────────────────────────────────────────────
def _parse_episodes(spec, n_total):
    """
    Parse --episode argument into a sorted list of episode indices.

    spec=None              → all episodes
    spec=["3"]             → [3]
    spec=["0","3","7"]     → [0, 3, 7]
    spec=["0-10"]          → [0,1,...,10]
    spec=["0-5","8","12-15"] → [0,1,2,3,4,5,8,12,13,14,15]
    """
    if spec is None:
        return list(range(n_total))

    indices = set()
    for token in spec:
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2:
                raise ValueError(f"Invalid range: '{token}' (use start-end)")
            start, end = int(parts[0]), int(parts[1])
            indices.update(range(start, end + 1))
        else:
            indices.add(int(token))

    result = sorted(i for i in indices if 0 <= i < n_total)
    out_of_range = sorted(i for i in indices if not (0 <= i < n_total))
    if out_of_range:
        print(f"Warning: episode indices out of range (0–{n_total-1}), skipping: {out_of_range}")
    return result


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Visualize LeRobot v3.0 teleoperation data with Rerun (requires lerobot>=0.5).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python src/viz_rerun_v3.py /path/to/dataset\n"
            "  python src/viz_rerun_v3.py /path/to/dataset -e 3\n"
            "  python src/viz_rerun_v3.py /path/to/dataset -e 0 3 7\n"
            "  python src/viz_rerun_v3.py /path/to/dataset -e 0-10\n"
            "  python src/viz_rerun_v3.py /path/to/dataset -e 0-5 8 12-15\n"
            "  python src/viz_rerun_v3.py /path/to/dataset --save out.rrd\n"
        ),
    )
    parser.add_argument(
        "dataset",
        help="LeRobot dataset directory (must contain meta/info.json)",
    )
    parser.add_argument(
        "--episode", "-e", nargs="+", default=None,
        metavar="EP",
        help=(
            "Episodes to visualize. Accepts:\n"
            "  single:  -e 3\n"
            "  multiple: -e 0 3 7\n"
            "  range:   -e 0-10\n"
            "  mixed:   -e 0-5 8 12-15\n"
            "(default: all episodes)"
        ),
    )
    parser.add_argument(
        "--save", "-s", type=str, default=None,
        help="Save recording to .rrd file instead of spawning the viewer",
    )
    parser.add_argument(
        "--raw-tactile",
        action="store_true",
        help="全零触觉不打灰底、不打印占位说明，按 parquet 原样显示（纯黑）",
    )
    args = parser.parse_args()

    # resolve to absolute path so the script works from any CWD
    dataset_path = os.path.abspath(args.dataset)

    if not os.path.exists(dataset_path):
        print(f"Error: path not found: {dataset_path}")
        sys.exit(1)

    info_json = os.path.join(dataset_path, "meta", "info.json")
    if not os.path.exists(info_json):
        print("Error: not a LeRobot dataset (missing meta/info.json)")
        sys.exit(1)

    import json as _json

    with open(info_json) as _f:
        _meta = _json.load(_f)
    _cv = str(_meta.get("codebase_version", ""))
    if not _cv.startswith("v3"):
        print(
            f"Error: dataset is {_cv!r} (viz_rerun_v3 expects v3.x). "
            "For v2.1 data use viz_rerun.py instead."
        )
        sys.exit(1)

    try:
        import lerobot  # noqa: F401
    except ImportError:
        print(
            "Error: viz_rerun_v3 requires the Python package 'lerobot' (>=0.5).\n"
            "  Example: pip install 'lerobot>=0.5.0'\n"
            "  Or: source /path/to/VB-VLA/.venv-lr-merge/bin/activate"
        )
        sys.exit(1)

    # ── initialise Rerun ──────────────────────────────────────────────────────
    blueprint = make_blueprint()
    rr.init("robot_visualization", spawn=(args.save is None))
    if args.save:
        rr.save(args.save, default_blueprint=blueprint)
    else:
        rr.send_blueprint(blueprint)

    # ── static geometry ───────────────────────────────────────────────────────
    print("Loading meshes...")
    meshes = load_static_meshes()
    log_static_geometry(meshes)
    print(f"  gripper: {'✓' if 'gripper_left' in meshes else '✗ (STL not found)'}  "
          f"controllers: {'✓' if 'controller_left' in meshes else '✗ (STL not found)'}")

    # ── episode data ──────────────────────────────────────────────────────────
    meta = _meta
    n_episodes = meta["total_episodes"]
    print(f"LeRobot v3.0 dataset: {meta['total_frames']:,} frames | {n_episodes} episodes")

    ep_indices = _parse_episodes(args.episode, n_episodes)

    global_frame = 0
    for ep_idx in ep_indices:
        rr.set_time("episode", sequence=ep_idx)
        print(f"  ep {ep_idx:3d}:", end="", flush=True)
        try:
            data = load_lerobot_episode(
                dataset_path,
                ep_idx,
                print_tactile_zero_note=not args.raw_tactile,
            )
            data["_viz_raw_tactile"] = bool(args.raw_tactile)
        except FileNotFoundError as e:
            print(f"  skip (not found: {e})")
            continue
        trajectories = {r: [] for r in ROBOT_IDS}
        max_frames = len(data["robot0"]["poses"])
        print(f" {max_frames} frames", end="", flush=True)
        for frame_idx in range(max_frames):
            log_frame(frame_idx, data, trajectories, global_frame)
            global_frame += 1
        print("  ✓")

    print(f"\nDone — {global_frame} frames logged.")
    if args.save:
        print(f"Saved to: {args.save}")
    else:
        print("Rerun viewer opened. Use the timeline slider to scrub frames.")


if __name__ == "__main__":
    main()
