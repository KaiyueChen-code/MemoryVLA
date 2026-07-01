#!/usr/bin/env python3
"""Smoke-test the VB bimanual 20D NPZ dataloader used by MemoryVLA.

This test does not load the full MemoryVLA model. It verifies the path:
    custom_finetuning/1.0.0 -> VBBimanualNPZVLADataset -> collator
and checks that actions are batched as [B, H, 20].
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vla.materialize import get_vla_dataset_and_collator


class DummyTokenizer:
    model_max_length = 128
    pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True):
        del add_special_tokens
        ids = [1]
        ids += [min(250, max(3, ord(ch) % 251)) for ch in text[:96]]
        ids += [2]
        return SimpleNamespace(input_ids=ids)


class DummyPromptBuilder:
    def __init__(self, _model_family: str = "openvla") -> None:
        self.turns: list[tuple[str, str]] = []

    def add_turn(self, role: str, message: str) -> None:
        self.turns.append((role, message))

    def get_prompt(self) -> str:
        return "\n".join(f"{role}: {message}" for role, message in self.turns)


def dummy_image_transform(image: Image.Image) -> torch.Tensor:
    # Keep this close to the full model contract: CHW float tensor.
    image = image.resize((224, 224))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test VB bimanual NPZ dataloader.")
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("../datasets/memoryvla/custom_finetuning/1.0.0"),
        help="Path to custom_finetuning/1.0.0.",
    )
    parser.add_argument("--future_action_window_size", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset, _action_tokenizer, collator = get_vla_dataset_and_collator(
        data_root_dir=args.data_root,
        data_mix="custom_finetuning",
        image_transform=dummy_image_transform,
        tokenizer=DummyTokenizer(),
        prompt_builder_fn=DummyPromptBuilder,
        default_image_resolution=(3, 224, 224),
        future_action_window_size=args.future_action_window_size,
        dataloader_type="vb_npz",
        image_aug=False,
    )

    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collator, num_workers=0)
    batch = next(iter(loader))
    print("VB NPZ dataloader smoke passed")
    print(f"  dataset length : {len(dataset)}")
    print(f"  pixel_values   : {tuple(batch['pixel_values'].shape)} {batch['pixel_values'].dtype}")
    print(f"  input_ids      : {tuple(batch['input_ids'].shape)} {batch['input_ids'].dtype}")
    print(f"  attention_mask : {tuple(batch['attention_mask'].shape)} {batch['attention_mask'].dtype}")
    print(f"  actions        : {tuple(batch['actions'].shape)} {batch['actions'].dtype}")
    print(f"  action_masks   : {tuple(batch['action_masks'].shape)} {batch['action_masks'].dtype}")
    print(f"  timesteps      : {batch['timesteps']}")
    print(f"  episode_ids    : {batch['episode_ids']}")

    expected_horizon = args.future_action_window_size + 1
    assert batch["actions"].shape == (args.batch_size, expected_horizon, 20)
    assert batch["action_masks"].shape == (args.batch_size, expected_horizon, 20)


if __name__ == "__main__":
    main()

