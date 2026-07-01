#!/usr/bin/env python3
"""Tiny overfit test for VB-VLA bimanual 20D MemoryVLA data.

This is not the final MemoryVLA model. It is a fast sanity check that verifies:
  - the exported NPZ RLDS-style dataset can be sampled as action chunks
  - inputs and targets have the expected shapes
  - a small model can overfit the 20D action supervision

Once this passes, wire the same dataset into MemoryVLA's full action expert.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_DATASET_PATH = REPO_ROOT / "vla" / "vb_bimanual_npz_dataset.py"
_DATASET_SPEC = importlib.util.spec_from_file_location("vb_bimanual_npz_dataset", _DATASET_PATH)
if _DATASET_SPEC is None or _DATASET_SPEC.loader is None:
    raise ImportError(f"Cannot load dataset module from {_DATASET_PATH}")
_DATASET_MODULE = importlib.util.module_from_spec(_DATASET_SPEC)
_DATASET_SPEC.loader.exec_module(_DATASET_MODULE)
VBBimanualNPZDataset = _DATASET_MODULE.VBBimanualNPZDataset
collate_vb_bimanual_npz = _DATASET_MODULE.collate_vb_bimanual_npz


class TinyVBActionOverfitNet(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, action_horizon: int, image_channels: int = 3) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.image_encoder = nn.Sequential(
            nn.Conv2d(image_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 128, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, action_horizon * action_dim),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        image_feat = self.image_encoder(image)
        state_feat = self.state_encoder(state)
        out = self.head(torch.cat([image_feat, state_feat], dim=-1))
        return out.reshape(image.shape[0], self.action_horizon, self.action_dim)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit a tiny model on VB bimanual 20D action chunks.")
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("../datasets/memoryvla/custom_finetuning/1.0.0"),
        help="Path to custom_finetuning/1.0.0.",
    )
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image_mode", choices=["stitched", "left", "right"], default="stitched")
    parser.add_argument("--image_height", type=int, default=64)
    parser.add_argument("--image_width", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_path", type=Path, default=Path("runs/vb_bimanual_20d_overfit/tiny_overfit.pt"))
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_cuda = (not args.cpu) and torch.cuda.is_available()
    if use_cuda:
        major, minor = torch.cuda.get_device_capability()
        # Current stable wheels in this workspace do not support RTX 50-series sm_120.
        if major >= 12:
            print(
                f"[WARN] CUDA device capability sm_{major}{minor} is not supported by this PyTorch build; "
                "falling back to CPU. Use --cpu to silence this warning."
            )
            use_cuda = False
    device = torch.device("cuda" if use_cuda else "cpu")

    dataset = VBBimanualNPZDataset(
        root=args.data_root,
        action_horizon=args.action_horizon,
        image_mode=args.image_mode,
        image_size=(args.image_height, args.image_width),
        normalize_actions=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_vb_bimanual_npz,
        drop_last=False,
    )

    model = TinyVBActionOverfitNet(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        action_horizon=args.action_horizon,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    print("VB bimanual 20D overfit")
    print(f"  data_root      : {args.data_root.resolve()}")
    print(f"  samples        : {len(dataset)}")
    print(f"  state/action   : {dataset.state_dim}/{dataset.action_dim}")
    print(f"  action_horizon : {args.action_horizon}")
    print(f"  image_mode     : {args.image_mode}")
    print(f"  device         : {device}")

    step = 0
    last_loss = None
    while step < args.steps:
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            target = batch["actions"].to(device, non_blocking=True)

            pred = model(image, state)
            loss = loss_fn(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            last_loss = float(loss.detach().cpu())
            if step == 0 or (step + 1) % args.log_every == 0:
                with torch.no_grad():
                    pred_raw = dataset.unnormalize_actions(pred[:1]).detach().cpu()
                    gt_raw = batch["raw_actions"][:1]
                    mae_raw = (pred_raw - gt_raw).abs().mean().item()
                print(f"step {step + 1:05d} | loss {last_loss:.6f} | raw_action_mae {mae_raw:.6f}")

            step += 1
            if step >= args.steps:
                break

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
            "dataset_info": dataset.dataset_info,
            "final_loss": last_loss,
        },
        args.save_path,
    )
    summary_path = args.save_path.with_suffix(".json")
    summary_path.write_text(
        json.dumps(
            {
                "final_loss": last_loss,
                "samples": len(dataset),
                "action_dim": dataset.action_dim,
                "state_dim": dataset.state_dim,
                "action_horizon": args.action_horizon,
                "checkpoint": str(args.save_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved checkpoint: {args.save_path}")
    print(f"Saved summary   : {summary_path}")


if __name__ == "__main__":
    main()
