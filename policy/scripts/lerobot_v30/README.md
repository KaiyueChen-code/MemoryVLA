# LeRobot v3.0（v30）数据处理（与旧版隔离）

本目录用于**全面采用 LeRobot v3.0 数据格式**（codebase_version = `v3.0`）。

## 背景

- 旧脚本 `policy/scripts/convert_raw_to_lerobot_smooth.py` 写出的是 **v2.1** 数据集格式。
- `lerobot >= 0.5` 的 `lerobot-edit-dataset merge` 等工具只接受 **v3.0** 数据集。
- 因此我们在本目录新增一套**直接写出 v3.0** 的转换脚本，输出与旧版分开。

## 输出位置（和旧版区分开）

默认输出到 `HF_LEROBOT_HOME/<repo_id>`。

- 旧版（v2.1）通常是：`<namespace>/<task_name>` 或分段 `<namespace>/<task_name>_c0`
- 本目录脚本默认是：`<namespace>/<task_name>_v30` 或分段 `<namespace>/<task_name>_v30_c0`

这样可以在同一台机器上同时保留 v2.1 与 v3.0 产物。

## 使用

在安装了 `lerobot >= 0.5` 的环境中运行（你仓库里已经有 `.venv-lr-merge` 这套环境可以用）。

示例：

```bash
python policy/scripts/lerobot_v30/convert_raw_to_lerobot_smooth_v30.py \
  --task_name=YOUR_TASK \
  --output_repo_id=chaoyi/YOUR_TASK_v30 \
  --overwrite
```

分段转换（用于大数据集）：

```bash
python policy/scripts/lerobot_v30/convert_raw_to_lerobot_smooth_v30.py \
  --task_name=YOUR_TASK \
  --output_repo_id=chaoyi/YOUR_TASK_v30_c0 \
  --episode_begin=0 --episode_end=50 \
  --overwrite
```

