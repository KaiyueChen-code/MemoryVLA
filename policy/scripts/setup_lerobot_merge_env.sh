#!/usr/bin/env bash
# 在项目根目录创建 .venv-lr-merge（Python 3.12），安装 lerobot 0.5.x 及合并数据集所需的 CLI。
# lerobot 要求 torch>=2.2.1,<2.11.0，故先装 2.10 CPU 版再装 lerobot。
#
# 用法（在 VB-VLA 根目录）:
#   bash policy/scripts/setup_lerobot_merge_env.sh
#
set -eu
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${PYTHON312:-python3.12}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "未找到 $PY，请先安装 Python 3.12（例如: sudo apt install python3.12 python3.12-venv）" >&2
  exit 1
fi

if ! command -v gcc >/dev/null 2>&1; then
  echo "错误: 未找到 gcc。lerobot 会拉取 evdev 等包，需要从源码编译。" >&2
  echo "  请执行: sudo apt install build-essential python3.12-dev" >&2
  echo "  然后重新运行本脚本。" >&2
  exit 1
fi

echo "==> 使用 $($PY --version)，根目录: $ROOT"

if [[ -d .venv-lr-merge ]]; then
  echo "==> 已存在 .venv-lr-merge，将直接在其内安装/更新依赖（若要全新创建请先: rm -rf .venv-lr-merge）"
else
  "$PY" -m venv .venv-lr-merge
fi

# shellcheck source=/dev/null
source .venv-lr-merge/bin/activate

pip install -U pip wheel

echo "==> 安装 PyTorch 2.10（CPU），满足 lerobot 的 torch<2.11"
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu

echo "==> 安装 lerobot 0.5.0（PyPI 上 0.5.1 可能尚未发布，合并工具在 0.5.0 已包含）"
pip install "lerobot==0.5.0"

echo
echo "==> 验证"
command -v lerobot-edit-dataset && lerobot-edit-dataset --help | head -3

echo
echo "完成。合并数据集时执行:"
echo "  cd $ROOT && source .venv-lr-merge/bin/activate"
echo "  python policy/scripts/merge_lerobot_repos.py --merged_repo_id ... --sources ..."
