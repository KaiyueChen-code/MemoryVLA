#!/usr/bin/env python3
"""
合并多个 raw 批次（未跑 pipeline）到单一目录。使用拷贝方式，保留原始数据不变。
会合并 demos 和 all_trajectory，合并后需对 target 跑完整 pipeline（01,04,05,07）再 convert。

用法:
  python merge_raw_demos.py --source run1 run2 run3 --target merged

  python merge_raw_demos.py --source data/run1 data/run2 --target data/merged

  python merge_raw_demos.py --data_dir /path/to/data --source run1 run2 --target merged
"""

import argparse
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def collect_demo_dirs(sources: list[Path]) -> list[tuple[Path, Path]]:
    """从多个 source 收集 (demos_dir, demo_dir) 列表。"""
    pairs = []
    for src in sources:
        src = Path(src)
        if not src.exists():
            print(f"[WARN] 跳过不存在的路径: {src}")
            continue
        if (src / "demos").is_dir():
            demos_dir = src / "demos"
        elif src.name == "demos" and src.is_dir():
            demos_dir = src
        else:
            demos_dir = src
        for demo_dir in sorted(demos_dir.glob("demo_*")):
            if demo_dir.is_dir():
                pairs.append((demos_dir, demo_dir))
    return pairs


def merge_demos(
    sources: list[Path],
    target: Path,
    dry_run: bool = False,
) -> int:
    """
    拷贝 demos 到 target/demos/。若名称冲突，添加 _dupN 后缀。
    返回成功数。
    """
    target_demos = target / "demos"
    if not dry_run:
        target_demos.mkdir(parents=True, exist_ok=True)

    pairs = collect_demo_dirs(sources)
    if not pairs:
        print("[ERROR] 未找到任何 demo 目录")
        return 0

    existing_names = {d.name for d in target_demos.glob("demo_*") if d.is_dir()} if target_demos.exists() else set()
    count = 0

    for demos_dir, demo_dir in pairs:
        base_name = demo_dir.name
        dest_name = base_name
        n = 0
        while dest_name in existing_names:
            n += 1
            dest_name = f"{base_name}_dup{n}"
        existing_names.add(dest_name)
        dest = target_demos / dest_name

        if dry_run:
            print(f"  [dry-run] {demo_dir.name} -> {dest_name}")
            count += 1
            continue

        try:
            shutil.copytree(demo_dir, dest, dirs_exist_ok=False)
            count += 1
            if dest_name != base_name:
                print(f"  合并: {demo_dir.name} -> {dest_name} (名称冲突已重命名)")
        except Exception as e:
            print(f"  [ERROR] 跳过 {demo_dir.name}: {e}")

    return count


def _get_task_dir(src: Path) -> Path:
    """获取 source 对应的 task 目录。"""
    if src.name == "demos":
        return src.parent
    return src if (src / "demos").is_dir() else src


def merge_all_trajectory(
    sources: list[Path],
    target: Path,
    dry_run: bool = False,
) -> int:
    """合并各源的 all_trajectory 中的 quest_poses_*.json。"""
    target_traj = target / "all_trajectory"
    if not dry_run:
        target_traj.mkdir(parents=True, exist_ok=True)
    total = 0
    for src in sources:
        src = Path(src)
        task_dir = _get_task_dir(src)
        traj_dir = task_dir / "all_trajectory"
        if not traj_dir.exists():
            continue
        for jf in sorted(traj_dir.glob("quest_poses_*.json")):
            dest = target_traj / jf.name
            n = 0
            while dest.exists():
                n += 1
                dest = target_traj / f"{jf.stem}_part{n}{jf.suffix}"
            if not dry_run:
                shutil.copy2(jf, dest)
            total += 1
    if total > 0 and not dry_run:
        print(f"  已合并 all_trajectory: {total} 个 JSON 文件")
    return total


def main():
    parser = argparse.ArgumentParser(
        description="合并 raw 批次（拷贝方式，保留原始数据）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source",
        type=str,
        nargs="+",
        required=True,
        help="源 task 目录（可多个），如 data/run1 data/run2",
    )
    parser.add_argument(
        "--target",
        type=str,
        required=True,
        help="目标 task 目录，将创建 target/demos/ 和 target/all_trajectory/",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help=f"data 根目录，默认 {DATA_DIR}",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="仅打印将要执行的操作，不实际合并",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR
    root = data_dir.parent

    def resolve(p: str) -> Path:
        path = Path(p)
        if path.is_absolute():
            return path
        if str(path).startswith("data"):
            return (root / path).resolve()
        return (data_dir / path).resolve()

    sources = [resolve(s) for s in args.source]
    target = resolve(args.target)

    print("=" * 60)
    print("  合并 Raw Demos（拷贝模式，原始数据保留）")
    print("=" * 60)
    print(f"源: {[str(s) for s in sources]}")
    print(f"目标: {target}/")
    if args.dry_run:
        print("  [DRY-RUN] 不实际执行")
    print()

    count = merge_demos(sources, target, dry_run=args.dry_run)
    if count == 0:
        return 1

    merge_all_trajectory(sources, target, dry_run=args.dry_run)

    print()
    print(f"合并完成: {count} 个 demo")
    if not args.dry_run and count > 0:
        task_name = target.name
        print()
        print("下一步（对合并后的 target 跑完整 pipeline）:")
        print(f"  1. 01_crop_img.py, 04_get_aruco_pos.py, 05_get_width.py")
        print(f"  2. 07_generate_dataset_plan.py --task_name {task_name}")
        print(f"  3. convert_raw_to_lerobot_smooth.py --task_name {task_name}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())