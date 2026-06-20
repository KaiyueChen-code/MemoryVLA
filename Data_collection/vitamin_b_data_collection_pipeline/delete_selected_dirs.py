#!/usr/bin/env python3
"""
删除指定目录，或在某一根目录下按「文件夹 basename」批量删除。

1) 列出路径逐个删:
  python delete_selected_dirs.py --dry-run path/to/a path/to/b
  python delete_selected_dirs.py --yes path/to/a path/to/b

2) 在 demos 下删除所有名为 left_hand_img / right_hand_img 的目录:
  python delete_selected_dirs.py --dry-run --under data/raw_blue_clean01/demos \\
    --dir-name left_hand_img --dir-name right_hand_img
  python Data_collection/vitamin_b_data_collection_pipeline/delete_selected_dirs.py --yes --under data/raw_blue_clean01/demos \\
    --dir-name left_hand_img --dir-name right_hand_img
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def _collect_under(root: Path, basenames: list[str]) -> list[Path]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        return []
    out: list[Path] = []
    for name in basenames:
        for p in root.glob(f"**/{name}"):
            if p.is_dir() and p.name == name:
                out.append(p)
    return sorted(set(out))


def main() -> int:
    p = argparse.ArgumentParser(
        description="删除给定路径的目录，或在 --under 下按 --dir-name 批量删除。"
    )
    p.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[],
        help="要删除的目录路径（与 --under 二选一）",
    )
    p.add_argument(
        "--under",
        type=Path,
        default=None,
        help="在此目录下递归查找 --dir-name 指定的文件夹并删除",
    )
    p.add_argument(
        "--dir-name",
        action="append",
        default=[],
        metavar="NAME",
        help="与 --under 配合；目录基名须完全相等（可多次指定）",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将删除的内容，不真正删除",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="跳过交互确认",
    )
    p.add_argument(
        "--require-suffix",
        default="",
        metavar="SUFFIX",
        help="仅当目录名以该后缀结尾时才删除（用于显式路径模式）",
    )
    args = p.parse_args()

    targets: list[Path] = []

    if args.under is not None:
        if not args.dir_name:
            print("使用 --under 时必须至少指定一次 --dir-name。", file=sys.stderr)
            return 1
        if args.paths:
            print("不要同时使用显式 paths 与 --under。", file=sys.stderr)
            return 1
        root_resolved = args.under.expanduser().resolve()
        if not root_resolved.is_dir():
            print(
                f"[INFO] 根目录不存在或不是目录: {root_resolved}\n"
                f"       请在仓库根目录执行，或传入绝对路径。",
                file=sys.stderr,
            )
            return 1
        targets = _collect_under(args.under, args.dir_name)
    else:
        if not args.paths:
            print("请提供要删除的目录路径，或使用 --under + --dir-name。", file=sys.stderr)
            return 1
        for raw in args.paths:
            path = raw.expanduser().resolve()
            if not path.exists():
                print(f"[SKIP] 不存在: {path}", file=sys.stderr)
                continue
            if not path.is_dir():
                print(f"[SKIP] 不是目录: {path}", file=sys.stderr)
                continue
            suf = args.require_suffix
            if suf and path.name != suf and not path.name.endswith(suf):
                print(f"[SKIP] 目录名不以 {suf!r} 结尾: {path}", file=sys.stderr)
                continue
            targets.append(path)
        targets = sorted(set(targets))

    if not targets:
        if args.under is not None:
            names = ", ".join(repr(n) for n in args.dir_name)
            print(
                f"[INFO] 在 {root_resolved} 下未找到名为 {names} 的目录。\n"
                f"       若此前已批量删除过 left_hand_img / right_hand_img，这是正常现象。\n"
                f"       若预期应有文件，请确认当前工作目录是否为仓库根，且路径正确。",
                file=sys.stderr,
            )
        else:
            print("没有可删除的目录（路径不存在、不是目录或被 --require-suffix 过滤）。", file=sys.stderr)
        return 0

    for path in targets:
        print(f"{'[DRY-RUN] ' if args.dry_run else ''}DELETE -> {path}")

    print(f"合计: {len(targets)} 个目录。", file=sys.stderr)

    if args.dry_run:
        return 0

    if not args.yes:
        s = input(f"将永久删除上述 {len(targets)} 个目录，输入 yes 继续: ")
        if s.strip().lower() != "yes":
            print("已取消。")
            return 2

    for path in targets:
        shutil.rmtree(path)
        print(f"[OK] 已删除 {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
