#!/usr/bin/env python3
"""Convert a local LeRobot dataset to the VB bimanual MemoryVLA 20D NPZ format.

This script intentionally reads the LeRobot on-disk layout directly instead of
depending on a specific LeRobot Python package version. It supports the common
layout:

    <lerobot_root>/
      data/chunk-000/episode_000000.parquet
      videos/chunk-000/observation.images.camera0/episode_000000.mp4
      videos/chunk-000/observation.images.camera1/episode_000000.mp4
      meta/tasks.jsonl

Output:

    <output_root>/custom_finetuning/1.0.0/
      dataset_info.json
      manifest.json
      episodes/episode_000000.npz

The MemoryVLA contract used here is the already validated VB-VLA bimanual 20D
layout:
    left/right = delta xyz + rotation 6D columns + gripper
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from policy.memoryvla_bimanual.schema import SCHEMA


TACTILE_KEYS = [
    "observation.images.tactile_left_0",
    "observation.images.tactile_right_0",
    "observation.images.tactile_left_1",
    "observation.images.tactile_right_1",
]


class RunningStats:
    def __init__(self) -> None:
        self.count = 0
        self.sum: np.ndarray | None = None
        self.sumsq: np.ndarray | None = None
        self.min: np.ndarray | None = None
        self.max: np.ndarray | None = None

    def update(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.size == 0:
            return
        batch_sum = arr.sum(axis=0)
        batch_sumsq = np.square(arr).sum(axis=0)
        batch_min = arr.min(axis=0)
        batch_max = arr.max(axis=0)
        if self.sum is None:
            self.sum = batch_sum
            self.sumsq = batch_sumsq
            self.min = batch_min
            self.max = batch_max
        else:
            self.sum += batch_sum
            self.sumsq += batch_sumsq
            self.min = np.minimum(self.min, batch_min)
            self.max = np.maximum(self.max, batch_max)
        self.count += arr.shape[0]

    def as_dict(self) -> dict[str, Any]:
        if self.count == 0 or self.sum is None or self.sumsq is None or self.min is None or self.max is None:
            return {"count": 0}
        mean = self.sum / self.count
        var = np.maximum(self.sumsq / self.count - np.square(mean), 0.0)
        return {
            "count": int(self.count),
            "mean": mean.astype(np.float32).tolist(),
            "std": np.sqrt(var).astype(np.float32).tolist(),
            "min": self.min.astype(np.float32).tolist(),
            "max": self.max.astype(np.float32).tolist(),
        }


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_task_map(root: Path) -> dict[int, str]:
    task_map: dict[int, str] = {}
    for row in _load_jsonl(root / "meta" / "tasks.jsonl"):
        if "task_index" in row:
            task_map[int(row["task_index"])] = str(row.get("task", ""))
        elif "index" in row:
            task_map[int(row["index"])] = str(row.get("task", ""))
    return task_map


def _episode_index_from_path(path: Path) -> int:
    stem = path.stem
    if stem.startswith("episode_"):
        return int(stem.split("_", 1)[1])
    raise ValueError(f"Cannot parse episode index from {path}")


def _as_vector(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float32).reshape(-1)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float32).reshape(-1)
    if isinstance(value, str):
        return np.asarray(json.loads(value), dtype=np.float32).reshape(-1)
    return np.asarray(value, dtype=np.float32).reshape(-1)


def _stack_vector_column(df: pd.DataFrame, column: str, expected_dim: int) -> np.ndarray:
    if column not in df.columns:
        raise KeyError(f"Missing required LeRobot column: {column}")
    arr = np.stack([_as_vector(v) for v in df[column].to_list()], axis=0).astype(np.float32)
    if arr.shape[-1] != expected_dim:
        raise ValueError(f"Expected {column} dim={expected_dim}, got shape={arr.shape}")
    return arr


def _resize_rgb(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(image.astype(np.uint8), mode="RGB")
    if img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _decode_image_value(value: Any, root: Path, size: tuple[int, int]) -> np.ndarray:
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, Image.Image):
        arr = np.asarray(value.convert("RGB"))
    elif isinstance(value, dict):
        if "bytes" in value and value["bytes"] is not None:
            from io import BytesIO

            arr = np.asarray(Image.open(BytesIO(value["bytes"])).convert("RGB"))
        elif "path" in value and value["path"] is not None:
            path = Path(value["path"])
            if not path.is_absolute():
                path = root / path
            arr = np.asarray(Image.open(path).convert("RGB"))
        else:
            raise ValueError(f"Unsupported image dict keys: {list(value)}")
    elif isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            path = root / path
        arr = np.asarray(Image.open(path).convert("RGB"))
    else:
        raise TypeError(f"Unsupported image value type: {type(value)!r}")

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return _resize_rgb(arr.astype(np.uint8), size)


def _read_video_frames(video_path: Path, expected_len: int, size: tuple[int, int]) -> np.ndarray:
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")

    try:
        import imageio.v3 as iio

        frames = [_resize_rgb(np.asarray(frame)[..., :3], size) for frame in iio.imiter(video_path)]
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(_resize_rgb(frame_rgb, size))
        cap.release()

    if len(frames) < expected_len:
        raise ValueError(f"{video_path} has {len(frames)} frames, expected at least {expected_len}")
    return np.stack(frames[:expected_len], axis=0).astype(np.uint8)


def _find_episode_video(root: Path, episode_index: int, image_key: str, parquet_path: Path) -> Path | None:
    rel_chunk = parquet_path.parent.name
    candidates = [
        root / "videos" / rel_chunk / image_key / f"episode_{episode_index:06d}.mp4",
        root / "videos" / image_key / rel_chunk / f"episode_{episode_index:06d}.mp4",
        root / "videos" / image_key / f"episode_{episode_index:06d}.mp4",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted((root / "videos").rglob(f"{image_key}/episode_{episode_index:06d}.mp4"))
    return matches[0] if matches else None


def _load_image_sequence(
    *,
    root: Path,
    df: pd.DataFrame,
    image_key: str,
    episode_index: int,
    parquet_path: Path,
    size: tuple[int, int],
) -> np.ndarray:
    if image_key in df.columns:
        return np.stack([_decode_image_value(v, root, size) for v in df[image_key].to_list()], axis=0)

    video_path = _find_episode_video(root, episode_index, image_key, parquet_path)
    if video_path is None:
        raise FileNotFoundError(f"Could not find image column or video for key={image_key}, episode={episode_index}")
    return _read_video_frames(video_path, expected_len=len(df), size=size)


def _resolve_task(df: pd.DataFrame, task_map: dict[int, str], fallback: str) -> str:
    if "task" in df.columns and len(df):
        value = df["task"].iloc[0]
        if isinstance(value, str) and value:
            return value
    if "task_index" in df.columns and len(df):
        idx = int(df["task_index"].iloc[0])
        if task_map.get(idx):
            return task_map[idx]
    return fallback


def _timestamps(df: pd.DataFrame, fps: float) -> np.ndarray:
    if "timestamp" in df.columns:
        return np.asarray(df["timestamp"].to_numpy(), dtype=np.float64)
    if "frame_index" in df.columns:
        return np.asarray(df["frame_index"].to_numpy(), dtype=np.float64) / float(fps)
    return np.arange(len(df), dtype=np.float64) / float(fps)


def _episode_payload(
    *,
    root: Path,
    parquet_path: Path,
    output_episode_index: int,
    source_episode_index: int,
    args: argparse.Namespace,
    task_map: dict[int, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    df = pd.read_parquet(parquet_path)
    if len(df) == 0:
        raise ValueError(f"Empty episode parquet: {parquet_path}")

    state = _stack_vector_column(df, args.state_key, SCHEMA.state_dim)
    actions = _stack_vector_column(df, args.action_key, SCHEMA.action_dim)

    size = (int(args.image_size), int(args.image_size))
    image_left = _load_image_sequence(
        root=root,
        df=df,
        image_key=args.camera0_key,
        episode_index=source_episode_index,
        parquet_path=parquet_path,
        size=size,
    )
    image_right = _load_image_sequence(
        root=root,
        df=df,
        image_key=args.camera1_key,
        episode_index=source_episode_index,
        parquet_path=parquet_path,
        size=size,
    )

    n_steps = len(df)
    is_first = np.zeros(n_steps, dtype=np.bool_)
    is_last = np.zeros(n_steps, dtype=np.bool_)
    is_terminal = np.zeros(n_steps, dtype=np.bool_)
    is_first[0] = True
    is_last[-1] = True
    is_terminal[-1] = True

    task = _resolve_task(df, task_map, args.task)
    payload: dict[str, Any] = {
        SCHEMA.image_left_key: image_left,
        SCHEMA.image_right_key: image_right,
        SCHEMA.state_key: state,
        SCHEMA.action_key: actions,
        SCHEMA.task_key: np.asarray([task] * n_steps),
        SCHEMA.timestamp_key: _timestamps(df, fps=float(args.fps)),
        "is_first": is_first,
        "is_last": is_last,
        "is_terminal": is_terminal,
        "episode_first_frame.camera0": image_left[0],
        "episode_first_frame.camera1": image_right[0],
    }

    if args.stitched_image:
        payload[SCHEMA.image_stitched_key] = np.concatenate([image_left, image_right], axis=2)

    if args.include_tactile:
        for key in TACTILE_KEYS:
            try:
                payload[key] = _load_image_sequence(
                    root=root,
                    df=df,
                    image_key=key,
                    episode_index=source_episode_index,
                    parquet_path=parquet_path,
                    size=size,
                )
            except FileNotFoundError:
                continue

    metadata = {
        "episode_index": int(output_episode_index),
        "source_episode_index": int(source_episode_index),
        "source_parquet": str(parquet_path),
        "task_name": task,
        "num_steps": int(n_steps),
        "fps": float(args.fps),
        "action_dim": SCHEMA.action_dim,
        "state_dim": SCHEMA.state_dim,
        "action_frame": SCHEMA.action_frame,
        "action_layout": SCHEMA.action_layout,
        "source_camera0_key": args.camera0_key,
        "source_camera1_key": args.camera1_key,
        "has_stitched_image": bool(args.stitched_image),
        "has_tactile": bool(args.include_tactile),
    }
    payload["episode_metadata_json"] = np.asarray(json.dumps(_json_safe(metadata), ensure_ascii=False))
    return payload, metadata


def convert_dataset(args: argparse.Namespace) -> Path:
    root = Path(args.lerobot_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"LeRobot root does not exist: {root}")

    output_dir = Path(args.output_root).expanduser().resolve() / "custom_finetuning" / "1.0.0"
    episodes_dir = output_dir / "episodes"
    if args.overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    if output_dir.exists() and any(episodes_dir.glob("episode_*.npz")) and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_dir}. Use --overwrite to replace it.")
    episodes_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted((root / "data").rglob("episode_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No LeRobot episode parquet files found under {root / 'data'}")

    begin = max(0, int(args.episode_begin))
    end = len(parquet_files) if args.episode_end is None else min(int(args.episode_end), len(parquet_files))
    selected = parquet_files[begin:end]
    if not selected:
        raise ValueError(f"No episodes selected from range [{begin}, {end})")

    print("LeRobot -> MemoryVLA bimanual 20D export")
    print(f"  input : {root}")
    print(f"  output: {output_dir}")
    print(f"  episodes: [{begin}, {end}) / {len(parquet_files)}")
    print(f"  state/action: {SCHEMA.state_dim}/{SCHEMA.action_dim}")
    print(f"  cameras: {args.camera0_key}, {args.camera1_key}")

    task_map = _load_task_map(root)
    manifest: list[dict[str, Any]] = []
    state_stats = RunningStats()
    action_stats = RunningStats()
    failures: list[dict[str, str]] = []

    for out_idx, parquet_path in enumerate(tqdm(selected, desc="Converting episodes")):
        source_ep_idx = _episode_index_from_path(parquet_path)
        out_file = episodes_dir / f"episode_{out_idx:06d}.npz"
        try:
            payload, metadata = _episode_payload(
                root=root,
                parquet_path=parquet_path,
                output_episode_index=out_idx,
                source_episode_index=source_ep_idx,
                args=args,
                task_map=task_map,
            )
            np.savez_compressed(out_file, **payload)
            state_stats.update(payload[SCHEMA.state_key])
            action_stats.update(payload[SCHEMA.action_key])
            metadata["file"] = str(out_file.relative_to(output_dir))
            manifest.append(metadata)
        except Exception as exc:
            failures.append({"episode": str(parquet_path), "error": repr(exc)})
            if not args.skip_failed:
                raise
            print(f"[WARN] skipped {parquet_path}: {exc}")

    dataset_info = {
        "dataset_name": "custom_finetuning",
        "version": "1.0.0",
        "format": "vb_memoryvla_npz_rlds_style",
        "source_format": "lerobot",
        "source_root": str(root),
        "task_name": args.task,
        "num_episodes": len(manifest),
        "num_frames": int(sum(ep["num_steps"] for ep in manifest)),
        "failed_episodes": len(failures),
        "failures": failures,
        "state_dim": SCHEMA.state_dim,
        "action_dim": SCHEMA.action_dim,
        "action_frame": SCHEMA.action_frame,
        "action_layout": SCHEMA.action_layout,
        "image_left_key": SCHEMA.image_left_key,
        "image_right_key": SCHEMA.image_right_key,
        "state_key": SCHEMA.state_key,
        "action_key": SCHEMA.action_key,
        "task_key": SCHEMA.task_key,
        "timestamp_key": SCHEMA.timestamp_key,
        "fps": float(args.fps),
        "image_size": int(args.image_size),
        "source_keys": {
            "action": args.action_key,
            "state": args.state_key,
            "camera0": args.camera0_key,
            "camera1": args.camera1_key,
        },
        "use_tactile_img": bool(args.include_tactile),
        "use_stitched_image": bool(args.stitched_image),
        "state_stats": state_stats.as_dict(),
        "action_stats": action_stats.as_dict(),
    }

    (output_dir / "manifest.json").write_text(
        json.dumps({"episodes": _json_safe(manifest)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "dataset_info.json").write_text(
        json.dumps(_json_safe(dataset_info), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Done.")
    print(f"  episodes: {len(manifest)}")
    print(f"  frames  : {dataset_info['num_frames']}")
    print(f"  failed  : {len(failures)}")
    print(f"  output  : {output_dir}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot_root", required=True, help="Path to a local LeRobot dataset directory.")
    parser.add_argument(
        "--output_root",
        default=str(PROJECT_ROOT / "datasets" / "memoryvla_from_lerobot"),
        help="Output root. The script writes custom_finetuning/1.0.0 below this directory.",
    )
    parser.add_argument("--task", default="perform bimanual manipulation task", help="Fallback task instruction.")
    parser.add_argument("--action_key", default="action", help="LeRobot parquet action column.")
    parser.add_argument("--state_key", default="observation.state", help="LeRobot parquet state column.")
    parser.add_argument("--camera0_key", default="observation.images.camera0", help="LeRobot camera0 image key.")
    parser.add_argument("--camera1_key", default="observation.images.camera1", help="LeRobot camera1 image key.")
    parser.add_argument("--image_size", type=int, default=224, help="Square output image size.")
    parser.add_argument("--fps", type=float, default=30.0, help="Fallback FPS when timestamps are absent.")
    parser.add_argument("--episode_begin", type=int, default=0)
    parser.add_argument("--episode_end", type=int, default=None)
    parser.add_argument("--include_tactile", action="store_true", help="Copy tactile image streams when present.")
    parser.add_argument("--stitched_image", action="store_true", help="Also write observation.images.stitched.")
    parser.add_argument("--skip_failed", action="store_true", help="Skip episodes that fail conversion.")
    parser.add_argument("--overwrite", action="store_true", help="Delete existing output dataset first.")
    return parser.parse_args()


def main() -> None:
    convert_dataset(parse_args())


if __name__ == "__main__":
    main()
