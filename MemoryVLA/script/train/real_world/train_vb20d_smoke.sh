#!/usr/bin/env bash
set -euo pipefail

# Full MemoryVLA smoke test for VB-VLA bimanual 20D data.
#
# Required, choose one:
#   PRETRAINED_CHECKPOINT=/path/to/openvla-or-memoryvla/checkpoints/foo.pt
#   BASE_VLM=/path/to/prismatic-base-run-dir
#
# Optional:
#   DATA_ROOT=../datasets/memoryvla/custom_finetuning/1.0.0
#   RUN_ROOT=../runs/memoryvla_vb20d
#   NPROC=1
#   MAX_STEPS=100

DATA_ROOT="${DATA_ROOT:-../datasets/memoryvla/custom_finetuning/1.0.0}"
RUN_ROOT="${RUN_ROOT:-../runs/memoryvla_vb20d}"
NPROC="${NPROC:-1}"
MAX_STEPS="${MAX_STEPS:-100}"
BASE_VLM="${BASE_VLM:-}"
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-}"

EXTRA_ARGS=()
if [[ -n "${PRETRAINED_CHECKPOINT}" ]]; then
  EXTRA_ARGS+=(--pretrained_checkpoint "${PRETRAINED_CHECKPOINT}" --is_resume false)
elif [[ -n "${BASE_VLM}" ]]; then
  EXTRA_ARGS+=(--vla.base_vlm "${BASE_VLM}")
else
  echo "[ERROR] Set PRETRAINED_CHECKPOINT or BASE_VLM before running."
  echo "Example:"
  echo "  PRETRAINED_CHECKPOINT=/path/to/openvla-7b-prismatic/checkpoints/step-295000-epoch-40-loss=0.2200.pt bash script/train/real_world/train_vb20d_smoke.sh"
  exit 2
fi

torchrun --standalone --nnodes 1 --nproc-per-node "${NPROC}" train.py \
  --data_root_dir "${DATA_ROOT}" \
  --run_root_dir "${RUN_ROOT}" \
  --dataloader_type vb_npz \
  --action_dim 20 \
  --future_action_window_size 7 \
  --action_model_type DiT-S \
  --repeated_diffusion_steps 1 \
  --image_aug false \
  --load_all_data_for_training true \
  --vla.type prism-dinosiglip-224px+oxe+diffusion \
  --vla.data_mix custom_finetuning \
  --vla.expected_world_size "${NPROC}" \
  --vla.global_batch_size "${NPROC}" \
  --vla.per_device_batch_size 1 \
  --vla.max_steps "${MAX_STEPS}" \
  --vla.learning_rate 1e-4 \
  --trackers jsonl \
  "${EXTRA_ARGS[@]}"
