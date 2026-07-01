# VB-VLA 上复现 MemoryVLA 的完整方案与当前进度

## 1. 复现目标

本项目目标是在现有 VB-VLA 双臂 UMI 数据采集与真实机器人执行系统上，复现 MemoryVLA 的核心框架：

```text
视觉-语言观测
  -> perceptual/cognitive token
  -> memory bank
  -> memory-conditioned action expert
  -> 双臂机器人动作序列
```

与官方 MemoryVLA 不同的是，本项目不使用官方默认的单臂 7D action，而是坚持使用 VB-VLA 已经打通的双臂 20D action 表示。

原因是 VB-VLA 的采集、训练和部署链路已经围绕 20D action 闭环：

```text
left arm  = delta_xyz(3) + rotation_6D(6) + gripper(1) = 10D
right arm = delta_xyz(3) + rotation_6D(6) + gripper(1) = 10D
total     = 20D
```

因此本复现的核心策略是：

```text
不把 VB-VLA 改成 MemoryVLA 官方 7D/14D action，
而是把 MemoryVLA 改成适配 VB-VLA 的 20D 双臂 action。
```

## 2. 总体技术路线

完整复现路线如下：

```text
VB-VLA UMI raw data
  -> ArUco pose extraction
  -> image crop / tactile crop
  -> gripper width extraction
  -> dataset_plan.pkl
  -> MemoryVLA 20D NPZ/RLDS-style dataset
  -> MemoryVLA bimanual 20D dataloader
  -> MemoryVLA action_dim=20 training
  -> overfit validation
  -> memory ablation
  -> real robot deployment
```

其中 VB-VLA 继续作为：

```text
1. 数据采集系统
2. 时间同步与延迟补偿系统
3. 双臂动作表示定义
4. 真实机器人执行系统
```

MemoryVLA 作为：

```text
1. 视觉语言模型 backbone
2. perceptual-cognitive memory module
3. memory-conditioned diffusion action expert
```

## 3. 当前数据格式

当前已经完成 VB-VLA raw data 到 MemoryVLA-ready dataset 的导出。

导出目录：

```text
datasets/memoryvla/custom_finetuning/1.0.0
```

目录结构：

```text
custom_finetuning/1.0.0/
  dataset_info.json
  manifest.json
  episodes/
    episode_000000.npz
    episode_000001.npz
```

每个 episode 中包含：

```text
observation.images.camera0              [T, 224, 224, 3]
observation.images.camera1              [T, 224, 224, 3]
observation.images.tactile_left_0       [T, 224, 224, 3]
observation.images.tactile_right_0      [T, 224, 224, 3]
observation.images.tactile_left_1       [T, 224, 224, 3]
observation.images.tactile_right_1      [T, 224, 224, 3]
observation.state                       [T, 20]
actions                                 [T, 20]
task                                    [T]
timestamp                               [T]
is_first / is_last / is_terminal        [T]
episode_first_frame.camera0             [224, 224, 3]
episode_first_frame.camera1             [224, 224, 3]
```

当前数据检查结果：

```text
episodes: 2
frames: 2066
failed episodes: 0
state_dim: 20
action_dim: 20
action_layout: left_xyz_rot6d_grip__right_xyz_rot6d_grip
```

## 4. 已完成的代码工作

### 4.1 VB-VLA 侧

新增数据导出脚本：

```text
policy/scripts/convert_raw_to_memoryvla_bimanual_rlds.py
```

功能：

```text
1. 读取 data/<task_name>/dataset_plan.pkl
2. 复用 VB-VLA 原有 raw episode loader
3. 构建 20D state/action
4. 保存 MemoryVLA-ready NPZ/RLDS-style dataset
5. 自动生成 dataset_info.json 和 manifest.json
```

新增一键数据处理 pipeline：

```text
Data_collection/run_data_collection_pipeline_memoryvla.py
```

执行流程：

```text
04_get_aruco_pos.py
01_crop_img.py
05_get_width.py
07_generate_dataset_plan.py
convert_raw_to_memoryvla_bimanual_rlds.py
```

新增 schema 和 action adapter：

```text
policy/memoryvla_bimanual/schema.py
policy/memoryvla_bimanual/action_adapter.py
```

其中主线 schema 固定为：

```text
state_dim = 20
action_dim = 20
action_frame = per_arm_local_quest
action_layout = left_xyz_rot6d_grip__right_xyz_rot6d_grip
```

### 4.2 MemoryVLA 侧

新增 VB 20D dataset：

```text
MemoryVLA/vla/vb_bimanual_npz_dataset.py
```

功能：

```text
1. 读取 VB 导出的 custom_finetuning/1.0.0
2. 按 action_horizon 构建 action chunk
3. 返回 [H, 20] action target
4. 支持 stitched / left / right image mode
5. 支持 tiny overfit 和 full MemoryVLA dataloader
```

新增 overfit 脚本：

```text
MemoryVLA/script/train/real_world/overfit_vb_bimanual_20d.py
```

功能：

```text
1. 用小模型验证数据是否可学习
2. 验证 image + state -> action chunk 的监督信号
3. 验证 action_dim=20 和 action_horizon=8 是否正确
4. 不依赖 full MemoryVLA 大模型
```

修改 MemoryVLA 入口：

```text
MemoryVLA/vla/materialize.py
MemoryVLA/vla/memory_vla.py
```

支持：

```text
dataloader_type = vb_npz
action_dim = 20
20D gripper index = 9, 19
```

## 5. 当前验证结果

已经完成 tiny overfit 验证。

训练命令：

```bash
uv run python MemoryVLA/script/train/real_world/overfit_vb_bimanual_20d.py \
  --data_root datasets/memoryvla/custom_finetuning/1.0.0 \
  --steps 1000 \
  --batch_size 16 \
  --log_every 50 \
  --cpu
```

当前结果：

```text
final_loss: 0.4584868848323822
samples: 2050
action_dim: 20
state_dim: 20
action_horizon: 8
checkpoint: runs/vb_bimanual_20d_overfit/tiny_overfit.pt
```

该结果说明：

```text
1. 数据读取正常
2. action chunk 构建正常
3. state/action 维度正常
4. 图像与 state 输入可以学习 20D action
5. VB-VLA 到 MemoryVLA 的数据接口已经初步打通
```

## 6. 下一步计划

### 6.1 Full MemoryVLA smoke test

下一步目标不是训练出高性能模型，而是验证完整 MemoryVLA 训练链路能吃当前数据。

目标：

```text
VB 20D dataset
  -> MemoryVLA dataloader
  -> MemoryVLA forward
  -> action_model output [B, 8, 20]
  -> loss backward
  -> checkpoint/log 保存
```

在 full model 训练前，先运行 dataloader smoke test：

```bash
uv run python MemoryVLA/script/train/real_world/smoke_vb_npz_dataloader.py \
  --data_root datasets/memoryvla/custom_finetuning/1.0.0 \
  --batch_size 2 \
  --future_action_window_size 7
```

当前已验证通过：

```text
VB NPZ dataloader smoke passed
dataset length : 2050
pixel_values   : (2, 3, 224, 224)
actions        : (2, 8, 20)
action_masks   : (2, 8, 20)
```

这说明 `vb_npz` dataloader 和 MemoryVLA collator 已经能正确产生 `[B, H, 20]` action batch。

推荐命令：

```bash
cd MemoryVLA

BASE_VLM=/path/to/openvla-or-prismatic-base \
bash script/train/real_world/train_vb20d_smoke.sh
```

也可以手动展开为：

```bash
BASE_VLM=/path/to/openvla-or-prismatic-base

torchrun --standalone --nnodes 1 --nproc-per-node 1 train.py \
  --data_root_dir ../datasets/memoryvla/custom_finetuning/1.0.0 \
  --run_root_dir ../runs/memoryvla_vb20d \
  --dataloader_type vb_npz \
  --action_dim 20 \
  --future_action_window_size 7 \
  --action_model_type DiT-S \
  --repeated_diffusion_steps 1 \
  --image_aug false \
  --load_all_data_for_training true \
  --vla.type prism-dinosiglip-224px+oxe+diffusion \
  --vla.base_vlm "${BASE_VLM}" \
  --vla.data_mix custom_finetuning \
  --vla.expected_world_size 1 \
  --vla.global_batch_size 1 \
  --vla.per_device_batch_size 1 \
  --vla.max_steps 100 \
  --vla.learning_rate 1e-4 \
  --trackers jsonl
```

### 6.2 环境问题

当前机器检测到 RTX 5080，之前 PyTorch 报过：

```text
CUDA capability sm_120 is not compatible with current PyTorch installation.
```

因此 full MemoryVLA 训练前需要解决 GPU 环境。

可选方案：

```text
1. 使用 A100 / 4090 / H100 等当前 PyTorch wheel 支持的 GPU
2. 安装支持 RTX 50 系 sm_120 的 PyTorch nightly / CUDA 版本
3. 当前机器只做 CPU tiny overfit，不跑 full MemoryVLA
```

### 6.3 Memory ablation

full smoke 通过后，需要做三组对照：

```text
M0: no memory / weak memory + 20D action
M1: short history + 20D action
M2: full MemoryVLA memory bank + 20D action
```

验证目标：

```text
1. memory module 是否能稳定训练
2. memory reset 是否正确
3. episode 之间 memory 是否不会串
4. memory-dependent task 是否优于 no-memory baseline
```

### 6.4 数据扩展

当前只有 2 条 episode，只能验证工程链路。

后续建议数据规模：

```text
debug set: 20-50 episodes
pilot set: 每个任务 50-100 episodes
main set: 每个任务 200-500 episodes
memory benchmark: 每个 memory-dependent task >= 300 episodes
```

建议任务类型：

```text
1. 双臂打开容器后记住目标并取出
2. 一只手遮挡/移动障碍物，另一只手操作目标
3. 先观察目标位置，后续目标被遮挡仍完成操作
4. 多物体顺序操作，后一步依赖前一步记忆
5. 一只手稳定物体，另一只手插入/放置
```

## 7. 代码管理建议

当前工作区有较多未提交内容，需要拆分管理。

建议分成两个核心提交。

### Commit 1: VB-VLA 数据导出

包含：

```text
docs/
policy/memoryvla_bimanual/
policy/scripts/convert_raw_to_memoryvla_bimanual_rlds.py
Data_collection/run_data_collection_pipeline_memoryvla.py
policy/src/openpi/training/config.py
```

提交信息建议：

```text
Add MemoryVLA bimanual 20D data export pipeline
```

### Commit 2: MemoryVLA 20D 适配与 overfit

包含：

```text
MemoryVLA/vla/vb_bimanual_npz_dataset.py
MemoryVLA/script/train/real_world/overfit_vb_bimanual_20d.py
MemoryVLA/vla/materialize.py
MemoryVLA/vla/memory_vla.py
```

提交信息建议：

```text
Add VB bimanual 20D dataset support for MemoryVLA
```

### 不建议提交的内容

训练数据和 checkpoint 不建议直接进 git：

```text
datasets/
runs/
*.npz
*.pt
```

建议加入 `.gitignore`：

```text
datasets/
runs/
*.pt
*.pth
*.npz
```

### 需要额外确认的已有改动

当前工作区还有：

```text
D Data_collection/run_data_collection_pipeline_zarr.py
m Data_selector
```

这两项看起来不属于 MemoryVLA 主线，需要确认是否是其他工作产生的改动。建议不要和 MemoryVLA 复现代码混在同一个 commit 里。

## 8. 当前阶段结论

当前已经完成：

```text
1. 明确双臂 20D action 作为复现主线
2. 打通 VB-VLA raw data 到 MemoryVLA-ready dataset
3. 完成 MemoryVLA 侧 VB 20D dataset 接入
4. 完成 tiny overfit 验证
5. 初步证明数据和 action supervision 可学习
```

下一阶段重点：

```text
1. 解决 full MemoryVLA 训练环境
2. 跑 full MemoryVLA smoke test
3. 扩大 debug dataset
4. 设计 memory-dependent tasks
5. 做 no-memory / short-history / full-memory ablation
6. 最后接入真实双臂机器人部署
```
