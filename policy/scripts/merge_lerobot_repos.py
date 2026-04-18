#!/usr/bin/env python3
"""
将多个本地 LeRobot 数据集（features 须一致）合并为一个 repo_id。

会按顺序尝试：
  1) PATH 中的 `lerobot-edit-dataset`（新版 lerobot 安装后提供）
  2) 当前解释器的 `python -m lerobot.scripts.lerobot_edit_dataset`（同上，不依赖 PATH）

若 openpi 固定了旧版 lerobot（git commit），可能没有上述入口，需在单独环境安装较新 lerobot 再合并，见脚本末尾错误提示。

示例：
  python merge_lerobot_repos.py \\
    --merged_repo_id eric/my_task_merged \\
    --sources eric/my_task_c0 eric/my_task_c1 eric/my_task_c2

sources 顺序即最终 episode 拼接顺序。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys


def _resolve_edit_dataset_argv0() -> list[str] | None:
    exe = shutil.which("lerobot-edit-dataset")
    if exe:
        return [exe]
    # find_spec 在顶层包不存在时可能抛 ModuleNotFoundError（而非返回 None）
    try:
        mod = importlib.util.find_spec("lerobot.scripts.lerobot_edit_dataset")
    except (ModuleNotFoundError, ValueError, ImportError):
        mod = None
    if mod is not None:
        return [sys.executable, "-m", "lerobot.scripts.lerobot_edit_dataset"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LeRobot datasets (lerobot-edit-dataset)")
    parser.add_argument(
        "--merged_repo_id",
        required=True,
        help="合并后的 repo_id（如 namespace/name）",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="源数据集 repo_id 列表，顺序即 episode 拼接顺序",
    )
    args = parser.parse_args()

    prefix = _resolve_edit_dataset_argv0()
    if not prefix:
        print(
            "错误: 未找到 LeRobot 数据集合并工具。\n"
            "  当前 Python 环境里没有 `lerobot-edit-dataset`，也没有模块 "
            "`lerobot.scripts.lerobot_edit_dataset`。\n"
            "  常见原因：openpi 把 lerobot 锁在旧 git commit，旧版未注册该 CLI。\n\n"
            "可选做法：\n"
            "  A) 使用项目里的合并专用环境（Python 3.12，先装 torch 再装 lerobot）：\n"
            "       cd ~/VB-VLA && bash policy/scripts/setup_lerobot_merge_env.sh\n"
            "       source .venv-lr-merge/bin/activate\n"
            "       python policy/scripts/merge_lerobot_repos.py --merged_repo_id ... --sources ...\n"
            "  B) 若可接受与 openpi 固定版本冲突，在当前环境执行：pip install 'lerobot==0.5.0'\n"
            "     （可能影响训练环境，请先备份/新建 conda env。）\n\n"
            "文档: https://huggingface.co/docs/lerobot/main/using_dataset_tools",
            file=sys.stderr,
        )
        sys.exit(1)

    repo_ids_json = json.dumps(list(args.sources))

    # lerobot 0.5.x：merge 用 --new_repo_id 作为合并后的数据集标识，不再使用 --repo_id
    cmd = [
        *prefix,
        "--new_repo_id",
        args.merged_repo_id,
        "--operation.type",
        "merge",
        "--operation.repo_ids",
        repo_ids_json,
    ]
    print("运行:", " ".join(cmd[:8]), f"... {repo_ids_json!r}")
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
