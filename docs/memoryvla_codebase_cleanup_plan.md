# MemoryVLA Reproduction Codebase Cleanup Plan

## Goal

This repository should keep the code and documents needed to reproduce the
MemoryVLA bimanual 20D pipeline, while keeping large datasets, model weights,
training outputs, and temporary transfer archives outside Git.

## Keep as Core Code

These files/directories are part of the MemoryVLA reproduction path and should
be kept under version control.

```text
MemoryVLA/
policy/memoryvla_bimanual/
policy/scripts/convert_raw_to_memoryvla_bimanual_rlds.py
policy/scripts/convert_lerobot_to_memoryvla_bimanual_rlds.py
Data_collection/run_data_collection_pipeline_memoryvla.py
docs/memoryvla_bimanual_architecture.md
docs/memoryvla_vb_vla_reproduction_report.md
docs/memoryvla_codebase_cleanup_plan.md
```

Important MemoryVLA-side files include:

```text
MemoryVLA/train.py
MemoryVLA/vla/materialize.py
MemoryVLA/vla/memory_vla.py
MemoryVLA/vla/vb_bimanual_npz_dataset.py
MemoryVLA/script/train/real_world/smoke_vb_npz_dataloader.py
MemoryVLA/script/train/real_world/overfit_vb_bimanual_20d.py
MemoryVLA/script/train/real_world/train_vb20d_smoke.sh
MemoryVLA/prismatic/models/backbones/llm/llama2.py
```

## Keep Locally, But Do Not Commit

These are required for experiments, but should stay out of Git.

```text
datasets/
runs/
data/
.venv/
MemoryVLA/pretrained/
vb_vla_memoryvla_smoke.tar.gz
```

Recommended storage:

```text
/root/autodl-tmp/VB-VLA/datasets
/root/autodl-tmp/VB-VLA/runs
/root/autodl-tmp/VB-VLA/MemoryVLA/pretrained
/root/autodl-tmp/huggingface
```

Then use symlinks from the repository when needed.

## Safe Cleanup Candidates

These can be deleted after confirming they have been transferred or are no
longer needed.

```text
vb_vla_memoryvla_smoke.tar.gz
runs/ old failed smoke runs
datasets/memoryvla/custom_finetuning debug datasets
datasets/memoryvla_from_lerobot/*_debug
__pycache__/
*.pyc
```

Do not delete full datasets or successful checkpoints unless they are backed up:

```text
datasets/lerobot/black_smash
datasets/memoryvla_from_lerobot/black_smash_full
runs/memoryvla_black_smash*
```

## Git Hygiene

The repository currently has large loose Git objects, probably caused by
temporary accidental adds of data/model files. Before committing, inspect Git
size and clean unreachable objects only after confirming the working tree is
safe.

Useful commands:

```bash
git status --short
git count-objects -vH
```

Potential cleanup command, run manually only when ready:

```bash
git reflog expire --expire=now --all
git gc --prune=now --aggressive
git count-objects -vH
```

## Recommended Commit Groups

Use small, understandable commits rather than one large commit.

```text
1. memoryvla-20d-schema-and-converters
2. memoryvla-vb-npz-dataloader
3. memoryvla-20d-training-smoke
4. memoryvla-reproduction-docs
5. gitignore-and-repo-cleanup
```

## Before Training on AutoDL

Check these paths on the training server:

```bash
readlink -f /root/VB-VLA/datasets
readlink -f /root/VB-VLA/runs
readlink -f /root/VB-VLA/MemoryVLA/pretrained
readlink -f /root/VB-VLA/.venv
du -sh /root/VB-VLA /root/autodl-tmp/VB-VLA /root/autodl-tmp/huggingface
```

