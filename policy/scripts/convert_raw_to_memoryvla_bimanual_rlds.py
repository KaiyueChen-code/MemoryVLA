#!/usr/bin/env python3
"""Export VB-VLA bimanual raw demos to a MemoryVLA-ready 20D RLDS-style dataset.

The exporter keeps VB-VLA's existing bimanual action contract:
    left/right = delta xyz + rotation 6D columns + gripper

Output layout:
    <output_root>/custom_finetuning/1.0.0/
      dataset_info.json
      manifest.json
      episodes/
        episode_000000.npz
        episode_000001.npz
        ...

Each episode npz contains step-aligned arrays:
    observation.images.camera0             uint8 [T,H,W,3]
    observation.images.camera1             uint8 [T,H,W,3]
    observation.images.stitched            optional uint8 [T,H,2W,3]
    observation.state                      float32 [T,20]
    actions                                float32 [T,20]
    task                                   unicode [T]
    timestamp                              float64 [T]
    is_first / is_last / is_terminal       bool [T]
    episode_first_frame.camera0            uint8 [H,W,3]
    episode_first_frame.camera1            uint8 [H,W,3]

This is deliberately RLDS-style rather than a full TFDS builder so it can be
generated with the project's normal runtime dependencies. A MemoryVLA dataloader
can consume this directly, or a later TFDS builder can wrap the same manifest.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
POLICY_SRC = PROJECT_ROOT / "policy" / "src"
if POLICY_SRC.is_dir() and str(POLICY_SRC) not in sys.path:
    sys.path.insert(0, str(POLICY_SRC))

try:
    from openpi.training import config as training_config

    HAS_TRAINING_CONFIG = True
except ImportError:
    training_config = None  # type: ignore[assignment]
    HAS_TRAINING_CONFIG = False

from policy.memoryvla_bimanual.schema import SCHEMA
from policy.scripts.convert_raw_to_lerobot_smooth import (
    _DEFAULT_FISHEYE_CENTER,
    _DEFAULT_FISHEYE_FILL_COLOR,
    _DEFAULT_FISHEYE_RADIUS,
    _DEFAULT_FPS,
    _DEFAULT_LEROBOT_OVERWRITE,
    _DEFAULT_NO_STATE,
    _DEFAULT_SMOOTH_SIGMA,
    _DEFAULT_TAG_SCALE,
    _DEFAULT_TACTILE_OUT,
    _DEFAULT_USE_INPAINT_TAG,
    _DEFAULT_USE_MASK,
    _DEFAULT_USE_TACTILE_IMG,
    _DEFAULT_VISUAL_OUT,
    _compute_state_action_dims,
    build_lerobot_frames,
    load_episode_from_raw,
)


def _default_language_instruction() -> list[str]:
    if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_CONFIG"):
        return list(training_config.DATA_CONVERT_CONFIG.language_instruction)
    if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_PROMPT"):
        return list(training_config.DATA_CONVERT_PROMPT)
    return ["perform bimanual manipulation task"]


def _default_output_root() -> str:
    if HAS_TRAINING_CONFIG and hasattr(training_config, "DATA_CONVERT_CONFIG"):
        cfg = training_config.DATA_CONVERT_CONFIG
        explicit = getattr(cfg, "memoryvla_output_root", None)
        if explicit:
            return str(explicit)
    return str(PROJECT_ROOT / "datasets" / "memoryvla")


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
        batch_count = arr.shape[0]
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
        self.count += batch_count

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


def _build_episode_payload(
    *,
    frames: list[dict[str, Any]],
    plan_episode: dict[str, Any],
    episode_index: int,
    task_name: str,
    global_episode_index: int,
    write_tactile: bool,
    write_stitched_image: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not frames:
        raise ValueError("Cannot build empty episode payload.")

    n_steps = len(frames)
    state = np.stack([np.asarray(f[SCHEMA.state_key], dtype=np.float32) for f in frames], axis=0)
    action = np.stack([np.asarray(f[SCHEMA.action_key], dtype=np.float32) for f in frames], axis=0)
    if state.shape[-1] != SCHEMA.state_dim:
        raise ValueError(f"Expected state_dim={SCHEMA.state_dim}, got {state.shape[-1]}")
    if action.shape[-1] != SCHEMA.action_dim:
        raise ValueError(f"Expected action_dim={SCHEMA.action_dim}, got {action.shape[-1]}")

    image_left = np.stack([np.asarray(f[SCHEMA.image_left_key], dtype=np.uint8) for f in frames], axis=0)
    image_right = np.stack([np.asarray(f[SCHEMA.image_right_key], dtype=np.uint8) for f in frames], axis=0)

    video_start, video_end = plan_episode["cameras"][0]["video_start_end"]
    timestamps = np.asarray(plan_episode.get("episode_timestamps", []), dtype=np.float64)
    if timestamps.size >= video_end:
        timestamps = timestamps[video_start:video_end]
    else:
        timestamps = np.arange(n_steps, dtype=np.float64) / float(plan_episode.get("fps", _DEFAULT_FPS))
    if timestamps.shape[0] != n_steps:
        timestamps = np.arange(n_steps, dtype=np.float64) / float(plan_episode.get("fps", _DEFAULT_FPS))

    is_first = np.zeros(n_steps, dtype=np.bool_)
    is_last = np.zeros(n_steps, dtype=np.bool_)
    is_terminal = np.zeros(n_steps, dtype=np.bool_)
    is_first[0] = True
    is_last[-1] = True
    is_terminal[-1] = True

    payload: dict[str, Any] = {
        SCHEMA.image_left_key: image_left,
        SCHEMA.image_right_key: image_right,
        SCHEMA.state_key: state,
        SCHEMA.action_key: action,
        SCHEMA.task_key: np.asarray([str(f.get("task", "")) for f in frames]),
        SCHEMA.timestamp_key: timestamps.astype(np.float64),
        "is_first": is_first,
        "is_last": is_last,
        "is_terminal": is_terminal,
        "episode_first_frame.camera0": image_left[0],
        "episode_first_frame.camera1": image_right[0],
    }

    if write_stitched_image:
        payload[SCHEMA.image_stitched_key] = np.concatenate([image_left, image_right], axis=2)

    if write_tactile:
        tactile_keys = [
            "observation.images.tactile_left_0",
            "observation.images.tactile_right_0",
            "observation.images.tactile_left_1",
            "observation.images.tactile_right_1",
        ]
        for key in tactile_keys:
            if key in frames[0]:
                payload[key] = np.stack([np.asarray(f[key], dtype=np.uint8) for f in frames], axis=0)

    metadata = {
        "episode_index": int(episode_index),
        "global_episode_index": int(global_episode_index),
        "task_name": task_name,
        "demo_name": plan_episode.get("demo_name", f"episode_{global_episode_index:06d}"),
        "demo_mode": plan_episode.get("demo_mode", "bimanual"),
        "num_steps": int(n_steps),
        "fps": float(plan_episode.get("fps", _DEFAULT_FPS)),
        "action_dim": SCHEMA.action_dim,
        "state_dim": SCHEMA.state_dim,
        "action_frame": SCHEMA.action_frame,
        "action_layout": SCHEMA.action_layout,
        "image_keys": [SCHEMA.image_left_key, SCHEMA.image_right_key],
        "has_stitched_image": bool(write_stitched_image),
        "has_tactile": bool(write_tactile),
    }
    payload["episode_metadata_json"] = np.asarray(json.dumps(_json_safe(metadata), ensure_ascii=False))
    return payload, metadata


def _write_dataset_info(
    *,
    output_dir: Path,
    task_name: str,
    args: argparse.Namespace,
    manifest: list[dict[str, Any]],
    state_stats: RunningStats,
    action_stats: RunningStats,
    fail_count: int,
) -> None:
    dataset_info = {
        "dataset_name": "custom_finetuning",
        "version": "1.0.0",
        "format": "vb_memoryvla_npz_rlds_style",
        "task_name": task_name,
        "num_episodes": len(manifest),
        "num_frames": int(sum(ep["num_steps"] for ep in manifest)),
        "failed_episodes": int(fail_count),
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
        "fps": int(args.fps),
        "visual_out_res": list(args.visual_out_res),
        "use_tactile_img": bool(args.use_tactile_img),
        "use_stitched_image": bool(args.stitched_image),
        "state_stats": state_stats.as_dict(),
        "action_stats": action_stats.as_dict(),
        "source": {
            "project_root": str(PROJECT_ROOT),
            "raw_task_dir": str(PROJECT_ROOT / "data" / task_name),
            "episode_begin": int(args.episode_begin),
            "episode_end": None if args.episode_end is None else int(args.episode_end),
        },
    }

    (output_dir / "manifest.json").write_text(
        json.dumps({"episodes": _json_safe(manifest)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "dataset_info.json").write_text(
        json.dumps(_json_safe(dataset_info), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def export_dataset(args: argparse.Namespace) -> Path:
    task_name = args.task_name
    input_path = PROJECT_ROOT / "data" / task_name
    demos_path = input_path / "demos"
    plan_path = input_path / "dataset_plan.pkl"
    if not plan_path.exists():
        raise FileNotFoundError(f"Missing dataset plan: {plan_path}. Run 07_generate_dataset_plan.py first.")

    plan_full = pickle.load(plan_path.open("rb"))
    begin = max(0, int(args.episode_begin))
    end = len(plan_full) if args.episode_end is None else min(int(args.episode_end), len(plan_full))
    if begin >= end:
        raise ValueError(f"Invalid episode range [{begin}, {end}) for {len(plan_full)} episodes.")
    plan = plan_full[begin:end]

    output_dir = Path(args.output_root).expanduser() / "custom_finetuning" / "1.0.0"
    episodes_dir = output_dir / "episodes"
    if args.overwrite and output_dir.exists():
        shutil.rmtree(output_dir)
    if output_dir.exists() and any(episodes_dir.glob("episode_*.npz")) and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_dir}. Use --overwrite to replace it.")
    episodes_dir.mkdir(parents=True, exist_ok=True)

    visual_out_res = tuple(args.visual_out_res)
    tactile_out_res = tuple(args.tactile_out_res)
    visual_input_res = visual_out_res
    tactile_input_res = tactile_out_res
    fisheye_mask_params = None
    if args.use_mask:
        fisheye_mask_params = {
            "radius": args.fisheye_radius,
            "center": args.fisheye_center,
            "fill_color": args.fisheye_fill_color,
        }

    language_instruction = args.language_instruction or _default_language_instruction()
    num_robots = 2
    auto_state_dim, auto_action_dim = _compute_state_action_dims(num_robots, args.no_state)
    if auto_state_dim != SCHEMA.state_dim or auto_action_dim != SCHEMA.action_dim:
        raise ValueError(
            f"20D bimanual schema requires state/action {SCHEMA.state_dim}/{SCHEMA.action_dim}, "
            f"but computed {auto_state_dim}/{auto_action_dim}. Disable --no_state."
        )

    print(f"MemoryVLA bimanual 20D export: {task_name}")
    print(f"  input : {input_path}")
    print(f"  output: {output_dir}")
    print(f"  episodes: [{begin}, {end}) / {len(plan_full)}")
    print(f"  visual_out_res: {visual_out_res}")
    print(f"  action_dim/state_dim: {SCHEMA.action_dim}/{SCHEMA.state_dim}")

    manifest: list[dict[str, Any]] = []
    state_stats = RunningStats()
    action_stats = RunningStats()
    fail_count = 0

    for local_ep_idx, plan_episode in enumerate(tqdm(plan, desc="Exporting MemoryVLA episodes")):
        global_ep_idx = begin + local_ep_idx
        out_file = episodes_dir / f"episode_{global_ep_idx:06d}.npz"
        try:
            episode_data = load_episode_from_raw(
                plan_episode=plan_episode,
                demos_path=demos_path,
                visual_out_res=visual_out_res,
                tactile_out_res=tactile_out_res,
                visual_input_res=visual_input_res,
                tactile_input_res=tactile_input_res,
                use_mask=args.use_mask,
                use_inpaint_tag=args.use_inpaint_tag,
                use_tactile_img=args.use_tactile_img,
                tag_scale=args.tag_scale,
                fisheye_mask_params=fisheye_mask_params,
            )
            frames = build_lerobot_frames(
                episode_data=episode_data,
                num_robots=num_robots,
                state_dim=SCHEMA.state_dim,
                action_dim=SCHEMA.action_dim,
                language_instruction=language_instruction,
                smooth_sigma=args.smooth_sigma,
                no_state=args.no_state,
                img_size=(visual_out_res[0], visual_out_res[1], 3),
            )
            payload, metadata = _build_episode_payload(
                frames=frames,
                plan_episode=plan_episode,
                episode_index=len(manifest),
                task_name=task_name,
                global_episode_index=global_ep_idx,
                write_tactile=args.use_tactile_img,
                write_stitched_image=args.stitched_image,
            )
            np.savez_compressed(out_file, **payload)
            state_stats.update(payload[SCHEMA.state_key])
            action_stats.update(payload[SCHEMA.action_key])
            metadata["file"] = str(out_file.relative_to(output_dir))
            manifest.append(metadata)
            del episode_data, frames, payload
            gc.collect()
        except Exception as exc:
            fail_count += 1
            print(f"\n[WARN] Skip episode {global_ep_idx}: {repr(exc)}")
            if fail_count <= 5:
                print(traceback.format_exc())

    _write_dataset_info(
        output_dir=output_dir,
        task_name=task_name,
        args=args,
        manifest=manifest,
        state_stats=state_stats,
        action_stats=action_stats,
        fail_count=fail_count,
    )

    print("\nMemoryVLA export complete")
    print(f"  output           : {output_dir}")
    print(f"  exported episodes: {len(manifest)}")
    print(f"  failed episodes  : {fail_count}")
    print(f"  frames           : {sum(ep['num_steps'] for ep in manifest)}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export VB-VLA raw bimanual data to MemoryVLA 20D RLDS-style npz dataset."
    )
    parser.add_argument("--task_name", required=True, help="VB-VLA raw task name under data/<task_name>.")
    parser.add_argument("--output_root", default=_default_output_root(), help="MemoryVLA data root.")
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=_DEFAULT_LEROBOT_OVERWRITE)
    parser.add_argument("--fps", type=int, default=_DEFAULT_FPS)
    parser.add_argument("--language_instruction", type=str, nargs="+", default=None)
    parser.add_argument("--smooth_sigma", type=float, default=_DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--no_state", action=argparse.BooleanOptionalAction, default=_DEFAULT_NO_STATE)
    parser.add_argument("--use_tactile_img", action=argparse.BooleanOptionalAction, default=_DEFAULT_USE_TACTILE_IMG)
    parser.add_argument("--use_mask", action=argparse.BooleanOptionalAction, default=_DEFAULT_USE_MASK)
    parser.add_argument("--fisheye_radius", type=int, default=_DEFAULT_FISHEYE_RADIUS)
    parser.add_argument("--fisheye_center", type=int, nargs=2, default=_DEFAULT_FISHEYE_CENTER)
    parser.add_argument("--fisheye_fill_color", type=int, nargs=3, default=_DEFAULT_FISHEYE_FILL_COLOR)
    parser.add_argument("--use_inpaint_tag", action=argparse.BooleanOptionalAction, default=_DEFAULT_USE_INPAINT_TAG)
    parser.add_argument("--tag_scale", type=float, default=_DEFAULT_TAG_SCALE)
    parser.add_argument("--visual_out_res", type=int, nargs=2, default=list(_DEFAULT_VISUAL_OUT), metavar=("H", "W"))
    parser.add_argument("--tactile_out_res", type=int, nargs=2, default=list(_DEFAULT_TACTILE_OUT), metavar=("H", "W"))
    parser.add_argument("--episode_begin", type=int, default=0)
    parser.add_argument("--episode_end", type=int, default=None)
    parser.add_argument("--stitched_image", action="store_true", help="Also write camera0|camera1 stitched images.")
    return parser.parse_args()


def main() -> None:
    export_dataset(parse_args())


if __name__ == "__main__":
    main()
