"""VB-VLA bimanual 20D NPZ dataset utilities for MemoryVLA experiments.

This loader consumes the dataset exported by:
    VB-VLA/policy/scripts/convert_raw_to_memoryvla_bimanual_rlds.py

It is intentionally independent from the TensorFlow RLDS stack so it can be
used for quick overfit tests before wiring the full MemoryVLA training loop.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, IterableDataset


IGNORE_INDEX = -100


class VBBimanualNPZDataset(Dataset):
    """Map-style dataset that returns fixed-horizon VB bimanual action chunks."""

    def __init__(
        self,
        root: str | Path,
        action_horizon: int = 8,
        image_mode: str = "stitched",
        image_size: tuple[int, int] = (64, 128),
        normalize_actions: bool = True,
        skip_last_zero_action: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.action_horizon = int(action_horizon)
        self.image_mode = image_mode
        self.image_size = tuple(int(x) for x in image_size)
        self.normalize_actions = bool(normalize_actions)
        self.skip_last_zero_action = bool(skip_last_zero_action)

        if self.action_horizon < 1:
            raise ValueError("action_horizon must be >= 1")
        if self.image_mode not in {"stitched", "left", "right"}:
            raise ValueError(f"Unsupported image_mode={self.image_mode!r}")

        manifest_path = self.root / "manifest.json"
        info_path = self.root / "dataset_info.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        if not info_path.exists():
            raise FileNotFoundError(f"Missing dataset info: {info_path}")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.dataset_info = json.loads(info_path.read_text(encoding="utf-8"))
        self.episodes = self.manifest.get("episodes", [])
        if not self.episodes:
            raise ValueError(f"No episodes listed in {manifest_path}")

        self.index: list[tuple[int, int]] = []
        self._episode_cache: dict[int, dict[str, Any]] = {}
        for episode_idx, episode_meta in enumerate(self.episodes):
            episode_len = int(episode_meta["num_steps"])
            max_start = episode_len - self.action_horizon
            if self.skip_last_zero_action:
                max_start -= 1
            if max_start < 0:
                continue
            for timestep in range(max_start + 1):
                self.index.append((episode_idx, timestep))
        if not self.index:
            raise ValueError(
                f"No valid samples for action_horizon={self.action_horizon}; "
                "collect longer episodes or reduce action_horizon."
            )

        action_stats = self.dataset_info.get("action_stats", {})
        self.action_mean = np.asarray(action_stats.get("mean", np.zeros(20)), dtype=np.float32)
        self.action_std = np.asarray(action_stats.get("std", np.ones(20)), dtype=np.float32)
        self.action_std = np.maximum(self.action_std, 1e-6)

    @property
    def action_dim(self) -> int:
        return int(self.dataset_info["action_dim"])

    @property
    def state_dim(self) -> int:
        return int(self.dataset_info["state_dim"])

    def __len__(self) -> int:
        return len(self.index)

    def _load_episode(self, episode_idx: int) -> dict[str, Any]:
        if episode_idx not in self._episode_cache:
            episode_file = self.root / self.episodes[episode_idx]["file"]
            if not episode_file.exists():
                raise FileNotFoundError(f"Missing episode file: {episode_file}")
            self._episode_cache[episode_idx] = dict(np.load(episode_file, allow_pickle=False))
        return self._episode_cache[episode_idx]

    def _image_at(self, episode: dict[str, Any], timestep: int) -> torch.Tensor:
        if self.image_mode == "stitched":
            if "observation.images.stitched" in episode:
                image = episode["observation.images.stitched"][timestep]
            else:
                image = np.concatenate(
                    [
                        episode["observation.images.camera0"][timestep],
                        episode["observation.images.camera1"][timestep],
                    ],
                    axis=1,
                )
        elif self.image_mode == "left":
            image = episode["observation.images.camera0"][timestep]
        else:
            image = episode["observation.images.camera1"][timestep]

        tensor = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255.0
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=self.image_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        return tensor

    def __getitem__(self, idx: int) -> dict[str, Any]:
        episode_idx, timestep = self.index[idx]
        episode = self._load_episode(episode_idx)

        actions = np.asarray(
            episode["actions"][timestep : timestep + self.action_horizon],
            dtype=np.float32,
        )
        if self.normalize_actions:
            actions = (actions - self.action_mean) / self.action_std

        task = str(episode["task"][timestep])
        sample = {
            "image": self._image_at(episode, timestep),
            "state": torch.from_numpy(np.asarray(episode["observation.state"][timestep], dtype=np.float32)),
            "actions": torch.from_numpy(actions),
            "raw_actions": torch.from_numpy(
                np.asarray(episode["actions"][timestep : timestep + self.action_horizon], dtype=np.float32)
            ),
            "task": task,
            "episode_idx": torch.tensor(episode_idx, dtype=torch.long),
            "timestep": torch.tensor(timestep, dtype=torch.long),
        }
        return sample

    def unnormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.action_mean, dtype=actions.dtype, device=actions.device)
        std = torch.as_tensor(self.action_std, dtype=actions.dtype, device=actions.device)
        return actions * std + mean


class VBBimanualNPZVLADataset(IterableDataset):
    """Iterable wrapper that emits batches compatible with MemoryVLA training."""

    def __init__(
        self,
        root: str | Path,
        image_transform,
        tokenizer,
        prompt_builder_fn,
        action_horizon: int = 8,
        image_mode: str = "stitched",
        normalize_actions: bool = True,
    ) -> None:
        self.map_dataset = VBBimanualNPZDataset(
            root=root,
            action_horizon=action_horizon,
            image_mode=image_mode,
            image_size=(224, 448) if image_mode == "stitched" else (224, 224),
            normalize_actions=normalize_actions,
        )
        self.root = self.map_dataset.root
        self.image_transform = image_transform
        self.tokenizer = tokenizer
        self.prompt_builder_fn = prompt_builder_fn
        self.action_horizon = int(action_horizon)
        self.image_mode = image_mode
        action_stats = self.map_dataset.dataset_info.get("action_stats", {})
        q01 = action_stats.get("min", self.map_dataset.action_mean.tolist())
        q99 = action_stats.get("max", (self.map_dataset.action_mean + self.map_dataset.action_std).tolist())
        self.dataset_statistics = {
            "custom_finetuning": {
                "action": {
                    "q01": q01,
                    "q99": q99,
                    "mean": self.map_dataset.action_mean.tolist(),
                    "std": self.map_dataset.action_std.tolist(),
                    "mask": [True] * self.map_dataset.action_dim,
                }
            }
        }

    def __len__(self) -> int:
        return len(self.map_dataset)

    def _pil_image_at(self, episode: dict[str, Any], timestep: int) -> Image.Image:
        if self.image_mode == "stitched":
            if "observation.images.stitched" in episode:
                image = episode["observation.images.stitched"][timestep]
            else:
                image = np.concatenate(
                    [
                        episode["observation.images.camera0"][timestep],
                        episode["observation.images.camera1"][timestep],
                    ],
                    axis=1,
                )
        elif self.image_mode == "left":
            image = episode["observation.images.camera0"][timestep]
        else:
            image = episode["observation.images.camera1"][timestep]
        return Image.fromarray(np.asarray(image, dtype=np.uint8))

    def _build_prompt_tensors(self, task: str) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_builder = self.prompt_builder_fn("openvla")
        conversation = [
            {"from": "human", "value": f"What action should the robot take to {task.lower()}?"},
            {"from": "gpt", "value": ""},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])
        input_ids = self.tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        return input_ids, labels

    def __iter__(self):
        # Deterministic infinite stream; the training loop controls max_steps.
        while True:
            for sample_idx in range(len(self.map_dataset)):
                episode_idx, timestep = self.map_dataset.index[sample_idx]
                episode = self.map_dataset._load_episode(episode_idx)
                task = str(episode["task"][timestep])
                input_ids, labels = self._build_prompt_tensors(task)

                actions = np.asarray(
                    episode["actions"][timestep : timestep + self.action_horizon],
                    dtype=np.float32,
                )
                if self.map_dataset.normalize_actions:
                    actions = (actions - self.map_dataset.action_mean) / self.map_dataset.action_std

                pil_image = self._pil_image_at(episode, timestep)
                pixel_values = self.image_transform(pil_image)

                yield {
                    "pixel_values": pixel_values,
                    "input_ids": input_ids,
                    "labels": labels,
                    "dataset_name": "custom_finetuning",
                    "actions": torch.from_numpy(actions),
                    "action_masks": torch.ones_like(torch.from_numpy(actions), dtype=torch.bool),
                    "timesteps": np.asarray([timestep], dtype=np.int64),
                    "episode_ids": np.asarray([episode_idx], dtype=np.int64),
                }


def collate_vb_bimanual_npz(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "state": torch.stack([item["state"] for item in batch], dim=0),
        "actions": torch.stack([item["actions"] for item in batch], dim=0),
        "raw_actions": torch.stack([item["raw_actions"] for item in batch], dim=0),
        "task": [item["task"] for item in batch],
        "episode_idx": torch.stack([item["episode_idx"] for item in batch], dim=0),
        "timestep": torch.stack([item["timestep"] for item in batch], dim=0),
    }
