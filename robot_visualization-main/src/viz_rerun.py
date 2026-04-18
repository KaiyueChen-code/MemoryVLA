#!/usr/bin/env python3
"""
Rerun-based robot teleoperation data visualization (LeRobot v2.1 format).

Replaces the PyRender/OpenCV pipeline with Rerun's interactive viewer.
Features:
  - 3D world view with EEF poses, trajectories, gripper and controller meshes
  - Camera and tactile image panels
  - Timeseries plots for EEF position and gripper width
  - Interactive timeline scrubbing across all episodes

Usage (run from any directory):
    python /path/to/src/viz_rerun.py /path/to/lerobot_dataset
    python /path/to/src/viz_rerun.py /path/to/dataset --episode 0
    python /path/to/src/viz_rerun.py /path/to/dataset --save output.rrd
"""

import sys
import os
from io import BytesIO
import numpy as np
from scipy.spatial.transform import Rotation
import rerun as rr
import rerun.blueprint as rrb

# ── project imports ──────────────────────────────────────────────────────────
_SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SRC)

# ── constants ─────────────────────────────────────────────────────────────────
ROBOT_IDS = [0, 1]
ROBOT_COLORS = {0: [220, 60, 60], 1: [60, 220, 60]}  # red / green


# ── mesh loading ──────────────────────────────────────────────────────────────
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
        "normals":  (mesh.vertex_normals.astype(np.float32)
                     if hasattr(mesh, "vertex_normals") else None),
    }


def load_static_meshes():
    """
    Load gripper and controller STL files once.
    Returns a dict with keys:
      gripper_left, gripper_right, controller_left, controller_right
    """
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
            rot[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
            base.apply_transform(rot)

            # left finger
            meshes["gripper_left"] = {
                "vertices": base.vertices.astype(np.float32),
                "faces":    base.faces.astype(np.int32),
                "normals":  base.vertex_normals.astype(np.float32),
            }

            # right finger  – mirror across Y axis
            right = base.copy()
            mirror = np.eye(4); mirror[1, 1] = -1
            right.apply_transform(mirror)
            meshes["gripper_right"] = {
                "vertices": right.vertices.astype(np.float32),
                "faces":    right.faces.astype(np.int32),
                "normals":  right.vertex_normals.astype(np.float32),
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
            ctrl_rot_quat = Rotation.from_euler("y", 90, degrees=True).as_quat()  # xyzw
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
    """6-dim pose (pos + rotvec) → 4×4 transform matrix."""
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = pose6[:3]
    T[:3, :3] = Rotation.from_rotvec(pose6[3:6]).as_matrix()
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


def load_lerobot_episode(dataset_path, episode_idx, *, print_tactile_zero_note=True):
    """
    Load one episode from a LeRobot v2.1 parquet dataset.

    Returns data dict compatible with log_frame():
      data['robot0']['poses']         list of 4×4 np.float32
      data['robot0']['gripper']       list of float
      data['robot0']['visual']        list of HxWx3 uint8 (or [])
      data['robot0']['left_tactile']  ...
      data['robot0']['right_tactile'] ...
      data['robot0']['left_pc']       [] (not available)
      data['robot0']['right_pc']      []
    """
    import pandas as pd

    chunk = episode_idx // 1000
    parquet_path = os.path.join(
        dataset_path,
        f"data/chunk-{chunk:03d}/episode_{episode_idx:06d}.parquet",
    )
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(parquet_path)

    df = pd.read_parquet(parquet_path)

    data = {f"robot{r}": {
        "poses": [], "gripper": [],
        "visual": [], "left_tactile": [], "right_tactile": [],
        "left_pc": [], "right_pc": [],
    } for r in ROBOT_IDS}

    # image column map  (lerobot column → robot / sensor)
    img_cols = {
        "observation.images.camera0":      ("robot0", "visual"),
        "observation.images.camera1":      ("robot1", "visual"),
        "observation.images.tactile_left_0":  ("robot0", "left_tactile"),
        "observation.images.tactile_right_0": ("robot0", "right_tactile"),
        "observation.images.tactile_left_1":  ("robot1", "left_tactile"),
        "observation.images.tactile_right_1": ("robot1", "right_tactile"),
    }
    available_img = {c: k for c, k in img_cols.items() if c in df.columns}

    state_dim = None
    n_rows = len(df)
    for row_i in range(n_rows):
        row = df.iloc[row_i]
        # ── parse state vector (supports single-arm=7 and bimanual=20) ───────
        state = np.asarray(row["observation.state"], dtype=np.float32).reshape(-1)
        if state_dim is None:
            state_dim = int(state.shape[0])

        # robot0 absolute pose always comes from the first 6 dims
        robot0_mat = _pose6_to_mat(state[0:6])
        robot0_grip = float(state[6]) if state.shape[0] >= 7 else 0.0
        data["robot0"]["poses"].append(robot0_mat)
        data["robot0"]["gripper"].append(robot0_grip)

        # robot1 is only available for bimanual layouts (expects rel pose in state[14:20])
        if state.shape[0] >= 20:
            rel_0to1_mat = _pose6_to_mat(state[14:20])
            robot1_mat = robot0_mat @ np.linalg.inv(rel_0to1_mat)
            robot1_grip = float(state[13])
            data["robot1"]["poses"].append(robot1_mat)
            data["robot1"]["gripper"].append(robot1_grip)

        # ── images: one slot per row per column (None if decode fails) so lengths match poses
        for col, (robot_key, sensor_key) in available_img.items():
            img = _decode_image_cell(row[col], dataset_root=dataset_path)
            data[robot_key][sensor_key].append(img)

    n_pose = len(data["robot0"]["poses"])
    for col, (robot_key, sensor_key) in available_img.items():
        if sensor_key not in ("left_tactile", "right_tactile"):
            continue
        n_ok = sum(1 for im in data[robot_key][sensor_key] if im is not None)
        if n_pose > 0 and n_ok == 0:
            v0 = df[col].iloc[0]
            print(
                f"[WARN] Decoded 0 frames for {col} (poses={n_pose}). "
                f"First-cell type={type(v0).__name__}. Install pillow if missing."
            )
            break

    _summarize_image_streams(data, available_img, n_pose)
    if print_tactile_zero_note:
        _maybe_print_tactile_placeholder_note(data, available_img)

    # If this episode is single-arm, keep robot1 empty to simplify downstream logging.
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
            quat   = Rotation.from_matrix(T[:3, :3]).as_quat()   # xyzw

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
        description="Visualize LeRobot teleoperation data with Rerun.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python src/viz_rerun.py /path/to/dataset\n"
            "  python src/viz_rerun.py /path/to/dataset -e 3\n"
            "  python src/viz_rerun.py /path/to/dataset -e 0 3 7\n"
            "  python src/viz_rerun.py /path/to/dataset -e 0-10\n"
            "  python src/viz_rerun.py /path/to/dataset -e 0-5 8 12-15\n"
            "  python src/viz_rerun.py /path/to/dataset --save out.rrd\n"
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
    parser.add_argument(
        "--skip", type=int, default=1, metavar="N",
        help="Frame subsampling factor: log 1 frame every N frames (default: 1 = no skip)",
    )
    args = parser.parse_args()
    if args.skip < 1:
        parser.error("--skip must be >= 1")

    # resolve to absolute path so the script works from any CWD
    dataset_path = os.path.abspath(args.dataset)

    if not os.path.exists(dataset_path):
        print(f"Error: path not found: {dataset_path}")
        sys.exit(1)

    if not os.path.exists(os.path.join(dataset_path, "meta", "info.json")):
        print("Error: not a LeRobot dataset (missing meta/info.json)")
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
    import json
    with open(os.path.join(dataset_path, "meta", "info.json")) as f:
        meta = json.load(f)
    n_episodes = meta["total_episodes"]
    print(f"LeRobot dataset: {meta['total_frames']:,} frames | {n_episodes} episodes")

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
        sampled_frames = (max_frames + args.skip - 1) // args.skip
        print(
            f" {max_frames} frames (logging {sampled_frames} with --skip {args.skip})",
            end="",
            flush=True,
        )
        for frame_idx in range(max_frames):
            if frame_idx % args.skip != 0:
                continue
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
