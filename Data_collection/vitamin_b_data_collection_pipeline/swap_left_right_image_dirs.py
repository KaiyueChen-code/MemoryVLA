#!/usr/bin/env python3
"""
Batch swap left/right image folders for each demo.

Use this when camera streams were wired/mapped in reverse during collection,
while pose data is already correct.

Examples:
  # Preview only
  python swap_left_right_image_dirs.py --task-name blue_clean_05 --dry-run

  # Execute swap (skip confirmation)
  python swap_left_right_image_dirs.py --task-name blue_clean_05 --yes

  # Use explicit demos directory
  python swap_left_right_image_dirs.py --demos-dir /abs/path/to/data/foo/demos --yes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_ROOT = PROJECT_ROOT / "data"


def _iter_demo_dirs(demos_dir: Path):
    for p in sorted(demos_dir.glob("demo_*")):
        if p.is_dir():
            yield p


def _collect_pairs(demos_dir: Path) -> tuple[list[tuple[Path, Path]], int]:
    pairs: list[tuple[Path, Path]] = []
    skipped = 0
    for demo_dir in _iter_demo_dirs(demos_dir):
        left = demo_dir / "left_hand_img"
        right = demo_dir / "right_hand_img"
        if left.is_dir() and right.is_dir():
            pairs.append((left, right))
        else:
            skipped += 1
    return pairs, skipped


def _swap_pair(left: Path, right: Path) -> None:
    tmp = left.parent / "__swap_tmp_left_right__"
    if tmp.exists():
        raise RuntimeError(f"Temporary path already exists: {tmp}")
    left.rename(tmp)
    right.rename(left)
    tmp.rename(right)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Swap left_hand_img and right_hand_img for each demo."
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default=None,
        help="Task name under data/, e.g. blue_clean_05",
    )
    parser.add_argument(
        "--demos-dir",
        type=Path,
        default=None,
        help="Explicit demos directory (overrides --task-name).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned swaps only.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt.",
    )
    args = parser.parse_args()

    if args.demos_dir is not None:
        demos_dir = args.demos_dir.expanduser().resolve()
    else:
        if not args.task_name:
            print("Please provide --task-name or --demos-dir.", file=sys.stderr)
            return 1
        demos_dir = (DATA_ROOT / args.task_name / "demos").resolve()

    if not demos_dir.is_dir():
        print(f"[ERROR] demos directory not found: {demos_dir}", file=sys.stderr)
        return 1

    pairs, skipped = _collect_pairs(demos_dir)
    if not pairs:
        print("[INFO] No demo folders with both left_hand_img and right_hand_img found.")
        if skipped > 0:
            print(f"[INFO] Demos skipped (missing one side): {skipped}")
        return 0

    for left, right in pairs:
        prefix = "[DRY-RUN]" if args.dry_run else "[PLAN]"
        print(f"{prefix} swap: {left} <-> {right}")

    print(f"[INFO] Ready to swap demos: {len(pairs)}")
    if skipped > 0:
        print(f"[INFO] Demos skipped (missing one side): {skipped}")

    if args.dry_run:
        return 0

    if not args.yes:
        confirm = input("Type 'yes' to continue: ").strip().lower()
        if confirm != "yes":
            print("Cancelled.")
            return 2

    done = 0
    for left, right in pairs:
        _swap_pair(left, right)
        done += 1
        print(f"[OK] swapped: {left.parent.name}")

    print(f"[DONE] Total swapped demos: {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
