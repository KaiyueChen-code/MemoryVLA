#!/usr/bin/env python3
"""
Preview crop + resize for one HBVCAM frame (3840x800 -> visual / tactile panels).

Use this to compare output resolutions and interpolation before re-running 01_crop_img.py.

Example:
  python preview_crop_single.py \
    --input /path/to/left_hand_0.jpg \
    --hand left \
    --visual_sizes 224 256 336 384 448 \
    --output_dir /tmp/crop_preview
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CROP_WIDTH = 1280
TOTAL_WIDTH = 3840
TOTAL_HEIGHT = 800

INTERP_MAP = {
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


def split_panels(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    if w < CROP_WIDTH * 3:
        raise ValueError(f"Expected width >= {CROP_WIDTH * 3}, got {w}x{h}")

    left_tactile = img[:, 0:CROP_WIDTH]
    visual = img[:, CROP_WIDTH : 2 * CROP_WIDTH]
    right_tactile = img[:, 2 * CROP_WIDTH : 3 * CROP_WIDTH]
    return left_tactile, visual, right_tactile


def apply_hand_rotation(
    hand: str, left_tactile: np.ndarray, visual: np.ndarray, right_tactile: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Match 01_crop_img.py
    _ = hand
    left_tactile = cv2.rotate(left_tactile, cv2.ROTATE_180)
    return left_tactile, visual, right_tactile


def resize_panel(
    panel: np.ndarray,
    out_w: int,
    out_h: int,
    interp: int,
    mode: str,
) -> np.ndarray:
    if mode == "stretch":
        return cv2.resize(panel, (out_w, out_h), interpolation=interp)

    if mode == "center_square":
        h, w = panel.shape[:2]
        side = min(h, w)
        x0 = (w - side) // 2
        y0 = (h - side) // 2
        square = panel[y0 : y0 + side, x0 : x0 + side]
        return cv2.resize(square, (out_w, out_h), interpolation=interp)

    if mode == "letterbox":
        h, w = panel.shape[:2]
        scale = min(out_w / w, out_h / h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(panel, (new_w, new_h), interpolation=interp)
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        x0 = (out_w - new_w) // 2
        y0 = (out_h - new_h) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_h] = resized
        return canvas

    raise ValueError(f"Unknown resize mode: {mode}")


def make_comparison_grid(images: list[tuple[str, np.ndarray]], tile_size: int = 256) -> np.ndarray:
    if not images:
        raise ValueError("No images to compose")

    rows = []
    for label, img in images:
        h, w = img.shape[:2]
        scale = tile_size / max(h, w)
        disp_w = max(1, int(round(w * scale)))
        disp_h = max(1, int(round(h * scale)))
        thumb = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

        bar_h = 28
        canvas = np.zeros((tile_size + bar_h, tile_size, 3), dtype=np.uint8)
        y0 = (tile_size - disp_h) // 2
        x0 = (tile_size - disp_w) // 2
        canvas[y0 : y0 + disp_h, x0 : x0 + disp_w] = thumb
        cv2.putText(
            canvas,
            label,
            (8, tile_size + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        rows.append(canvas)

    return np.hstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview one-frame HBVCAM crop/resize settings")
    parser.add_argument("--input", type=str, required=True, help="Path to one raw left/right_hand_*.jpg")
    parser.add_argument("--hand", type=str, default="left", choices=["left", "right"])
    parser.add_argument(
        "--visual_sizes",
        type=int,
        nargs="+",
        default=[224, 256, 336, 384, 448],
        help="Square output sizes to preview for visual panel",
    )
    parser.add_argument(
        "--tactile_size",
        type=int,
        nargs=2,
        default=[224, 224],
        metavar=("W", "H"),
        help="Output size for tactile preview",
    )
    parser.add_argument(
        "--resize_mode",
        type=str,
        default="stretch",
        choices=["stretch", "center_square", "letterbox"],
        help="stretch=current pipeline; center_square=800x800 center crop then resize",
    )
    parser.add_argument(
        "--interp",
        type=str,
        default="area",
        choices=sorted(INTERP_MAP),
        help="OpenCV interpolation for downscaling (area is usually best)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="crop_preview",
        help="Directory to write preview images",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {input_path}")

    h, w = img.shape[:2]
    print(f"[INFO] Input: {input_path}")
    print(f"[INFO] Source size: {w}x{h}")
    print(f"[INFO] Visual panel (before resize): {CROP_WIDTH}x{TOTAL_HEIGHT}")
    print(f"[INFO] Downscale factor to 224 (stretch): {CROP_WIDTH / 224:.2f}x width, {TOTAL_HEIGHT / 224:.2f}x height")
    print(f"[INFO] resize_mode={args.resize_mode}, interp={args.interp}")

    left_tactile, visual, right_tactile = split_panels(img)
    left_tactile, visual, right_tactile = apply_hand_rotation(
        args.hand, left_tactile, visual, right_tactile
    )

    stem = input_path.stem
    interp = INTERP_MAP[args.interp]
    tw, th = args.tactile_size

    cv2.imwrite(str(output_dir / f"{stem}_00_raw_full.jpg"), img)
    cv2.imwrite(str(output_dir / f"{stem}_01_visual_src_{CROP_WIDTH}x{TOTAL_HEIGHT}.jpg"), visual)
    cv2.imwrite(str(output_dir / f"{stem}_02_left_tactile_src.jpg"), left_tactile)
    cv2.imwrite(str(output_dir / f"{stem}_03_right_tactile_src.jpg"), right_tactile)

    grid_items: list[tuple[str, np.ndarray]] = []
    for size in args.visual_sizes:
        out = resize_panel(visual, size, size, interp, args.resize_mode)
        label = f"visual {size}x{size}"
        out_name = f"{stem}_visual_{size}x{size}_{args.resize_mode}_{args.interp}.jpg"
        cv2.imwrite(str(output_dir / out_name), out)
        grid_items.append((label, out))
        print(f"[SAVE] {out_name}")

    left_tactile_out = resize_panel(left_tactile, tw, th, interp, args.resize_mode)
    right_tactile_out = resize_panel(right_tactile, tw, th, interp, args.resize_mode)
    cv2.imwrite(str(output_dir / f"{stem}_left_tactile_{tw}x{th}.jpg"), left_tactile_out)
    cv2.imwrite(str(output_dir / f"{stem}_right_tactile_{tw}x{th}.jpg"), right_tactile_out)

    grid = make_comparison_grid(grid_items)
    grid_path = output_dir / f"{stem}_visual_compare_{args.resize_mode}_{args.interp}.jpg"
    cv2.imwrite(str(grid_path), grid)
    print(f"[SAVE] {grid_path}")
    print(f"[DONE] Preview written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
