#!/usr/bin/env bash
# 分段运行 convert_raw_to_lerobot_smooth.py，最后用 merge_lerobot_repos.py 合并。
#
# 使用前请修改下面的变量；按你的 episode 总数划分 [begin, end) 区间，区间互不重叠且并集为全集。
#
# 完整流程：
#   1) 设置 TASK_NAME、OUTPUT_BASE、各段 BEGIN/END/SUFFIX
#   2) bash policy/scripts/run_convert_chunks.sh
#   3) python3 policy/scripts/merge_lerobot_repos.py --merged_repo_id ... --sources ...
#
set -eu
set -o pipefail

POLICY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$POLICY_ROOT"
export PYTHONPATH="${POLICY_ROOT}/src:${PYTHONPATH:-}"

# ========== 按你的任务修改 ==========
TASK_NAME="raw_0402_merged"
# 合并前各段 repo_id 为 ${NAMESPACE}/${OUTPUT_BASE}_${SUFFIX}
NAMESPACE="eric"
OUTPUT_BASE="raw_0402"

# 每段：BEGIN END SUFFIX（end 为开区间，与 convert 脚本一致）
# 按 400+400 划分：751 集时为 [0,400) 400 条 + [400,751) 351 条
declare -a CHUNKS=(
  "0 300 c0"
  "300 600 c1"
  "600 751 c2"
)
# ====================================

CONVERT=(python3 scripts/convert_raw_to_lerobot_smooth.py
  --task_name "$TASK_NAME"
  --single_arm
  --use_tactile_img
  --use_inpaint_tag
  --image_writer_threads 10
  --image_writer_processes 5
)

for row in "${CHUNKS[@]}"; do
  read -r BEGIN END SUFFIX <<<"$row"
  REPO_ID="${NAMESPACE}/${OUTPUT_BASE}_${SUFFIX}"
  echo "========== 段 [$BEGIN, $END) -> $REPO_ID =========="
  "${CONVERT[@]}" \
    --output_repo_id "$REPO_ID" \
    --episode_begin "$BEGIN" \
    --episode_end "$END" \
    --overwrite
done

echo
echo "分段完成。合并（sources 顺序须与上面 CHUNKS 顺序一致）："
MERGED="${NAMESPACE}/${OUTPUT_BASE}_merged"
SOURCES=()
for row in "${CHUNKS[@]}"; do
  read -r _ _ SUFFIX <<<"$row"
  SOURCES+=("${NAMESPACE}/${OUTPUT_BASE}_${SUFFIX}")
done
echo "  python3 scripts/merge_lerobot_repos.py --merged_repo_id ${MERGED} --sources ${SOURCES[*]}"
echo
echo "若训练要用单一 repo_id，把 config 里 DATASET_TRAIN_NAME / repo_id 改成合并后的名字（如 ${MERGED}）。"
echo
echo "分段为 v2.1 时，若要用 lerobot 0.5 做 merge，需先 v2.1→v3.0："
echo "  同步本脚本中的 NAMESPACE / OUTPUT_BASE / CHUNKS 到 v21_to_v30_then_merge.sh，再:"
echo "  bash policy/scripts/v21_to_v30_then_merge.sh"
echo "  说明见 policy/scripts/LEROBOT_V21_V30_MERGE.md"
