# MemoryVLA Bimanual Reproduction Architecture for VB-VLA

This document defines the bimanual-first reproduction path for running
MemoryVLA on the VB-VLA UMI collection and real-robot stack.

## Goal

Reproduce MemoryVLA as a bimanual real-robot framework:

```text
VB-VLA UMI collection
  -> VB raw demos + dataset_plan.pkl
  -> LeRobot canonical dataset
  -> MemoryVLA bimanual RLDS dataset
  -> MemoryVLA bimanual fine-tuning
  -> MemoryVLA server
  -> VB-VLA BimanualUmiEnv real robot execution
```

The important decision is to keep VB-VLA as the source of truth for data
collection, synchronization, calibration, camera preprocessing, and robot
execution. MemoryVLA is added as a model and memory layer, not as a replacement
for the existing UMI infrastructure.

## Existing VB-VLA Interfaces

The current pipeline already provides the pieces needed for a bimanual
MemoryVLA port.

Data collection:

```text
Data_collection/run_data_collection_pipeline_le.py
  -> 04_get_aruco_pos.py
  -> 01_crop_img.py
  -> 05_get_width.py
  -> 07_generate_dataset_plan.py
  -> policy/scripts/convert_raw_to_lerobot_smooth.py
```

Real robot deployment:

```text
deploy_scripts/eval_real_bimanual_vb.py
  -> real_world/bimanual_umi_env.py
  -> real_world/real_inference_util.py
```

Current bimanual dimensions:

```text
state_dim = 20
  left  relative-start pose6 + left gripper1
  right relative-start pose6 + right gripper1
  left-in-right relative pose6

action_dim = 20
  left  delta xyz3 + rotation 6D columns + gripper1
  right delta xyz3 + rotation 6D columns + gripper1
```

The current deploy path converts this 20D relative action chunk into the 14D
absolute command expected by `BimanualUmiEnv.exec_actions`:

```text
env action = [left absolute quest pose6, left gripper,
              right absolute quest pose6, right gripper]
```

## MemoryVLA Bimanual Action Contract

MemoryVLA's public custom-data path is centered on a 7D end-effector action:

```text
single arm = delta_xyz3 + delta_rpy3 + gripper1
```

For VB-VLA, do not change the robot dataset to this 7D format. The primary
reproduction target is `MemoryVLA-Bimanual-20D`, because VB-VLA already uses a
stable 10D per-arm action representation and the real-robot deployment stack
already consumes it.

```text
bimanual MemoryVLA action_dim = 20

[left_delta_xyz3, left_rotation_6d_columns6, left_gripper1,
 right_delta_xyz3, right_rotation_6d_columns6, right_gripper1]
```

All deltas are expressed in the current arm's local Quest/TCP frame, matching
the existing VB-VLA relative action semantics:

```python
next_in_current = inv(current_pose) @ next_pose
```

This is the single most important invariant:

```text
training action frame == deployment action frame == current per-arm local frame
```

Do not train local-frame deltas and execute them as base-frame deltas.

The 14D `delta_xyz + delta_rpy + gripper` path is only a compatibility branch
for experiments that need to match the official MemoryVLA action interface.
It is not the recommended main path for VB-VLA.

## Image Contract

Start with the vision-only bimanual interface because it is closest to
MemoryVLA's vision-language-action setup:

```text
observation.images.camera0 = left hand visual image
observation.images.camera1 = right hand visual image
```

For MemoryVLA compatibility there are two viable encodings:

1. Multi-image native extension:
   - Add left/right camera token streams in the MemoryVLA dataloader and model
     input adapter.
   - Best long-term design.

2. Stitched image fallback:
   - Horizontally stitch `camera0` and `camera1` into one RGB image.
   - Minimal invasive change to MemoryVLA.
   - Use this for the first smoke test if the official code assumes a single
     image key.

The architecture supports both, but the first production target should be
multi-image native.

## Dataset Contract

The MemoryVLA RLDS export should be generated from VB raw demos or from the
LeRobot canonical dataset. Prefer raw demos for the first exporter because the
raw conversion already has access to pose matrices before 10D rotation encoding.

Target dataset:

```text
<memoryvla_data_root>/custom_finetuning/1.0.0
```

Per step:

```text
image_left              uint8 HWC
image_right             uint8 HWC
image_stitched          optional uint8 HWC
language_instruction    string
state                   float32[20]
action                  float32[20]
episode_first_frame     bool or first image reference
is_first                bool
is_last                 bool
is_terminal             bool
timestamp               float64
```

Episode-level metadata:

```text
episode_id
task_name
task_family
success
memory_condition
object_set
scene_id
camera_latency
pose_latency
action_frame = "per_arm_local_quest"
action_layout = "left_xyz_rot6d_grip__right_xyz_rot6d_grip"
```

## Model Changes in MemoryVLA

Minimum bimanual changes:

```text
data loader:
  action_dim: 20
  load image_left/image_right or image_stitched
  load state_dim: 20 if state conditioning is enabled

action expert:
  output_dim: 20
  action_horizon: start with 8 or 16

memory module:
  reset on episode boundary
  store perception/cognition tokens from both arms' images
  retrieve memory before action expert
```

Recommended first model variants:

```text
M0: no memory, bimanual 20D action
M1: short history, bimanual 20D action
M2: full MemoryVLA, bimanual 20D action
```

These three variants give a clean ablation and make debugging much easier.

## Server and Robot Client

Keep the existing VB-VLA robot environment. Add a MemoryVLA client beside the
current openpi policy client.

```text
BimanualUmiEnv.get_obs()
  -> MemoryVLABimanualClient.build_request()
  -> MemoryVLA server infer()
  -> action chunk float32[T, 20]
  -> real_world.real_inference_util.get_real_umi_action()
  -> SafetyFilter
  -> BimanualUmiEnv.exec_actions()
```

Request payload:

```text
image_left
image_right
text
episode_first_frame
state optional
timestamp
```

Response payload:

```text
actions: float32[action_horizon, 20]
memory_debug optional
```

## Safety Layer

Add safety after model output and before `env.exec_actions`.

Limits should be applied in 20D delta space before conversion and again in
absolute env command space after conversion:

```text
delta_xyz per step
rotation 6D validity / converted angular step
gripper min/max
workspace min/max for each TCP
minimum distance between left/right TCP
max command age
max action chunk length
```

The initial conservative limits should be intentionally slow:

```text
max_delta_xyz = 0.02 m
max_rotation_angle = 0.25 rad after converting rotation 6D to a matrix
action_horizon = 8
control_frequency = 10-20 Hz
```

## Task Design

Bimanual MemoryVLA should be evaluated on tasks where memory and coordination
matter, not only bimanual pick-place.

Pilot tasks:

```text
1. two-arm open container, remember target, retrieve object
2. left arm holds or reveals, right arm manipulates remembered object
3. observe object in one container, close/occlude, later retrieve by memory
4. sequential two-object sorting where later action depends on earlier state
5. one arm stabilizes object while the other performs insertion/placement
```

Dataset stages:

```text
debug: 20-50 episodes
pilot: 50-100 episodes per task
main: 200-500 episodes per task
memory benchmark: at least 300 episodes per memory-dependent task
```

## Implementation Milestones

1. Freeze bimanual action semantics.
   - Keep VB-VLA's existing 20D action as the canonical MemoryVLA action.
   - Validate one recorded episode: dataset action20 -> `get_real_umi_action`
     -> absolute env command -> replay plot.

2. Add RLDS exporter.
   - Input: VB raw demos + dataset_plan.pkl.
   - Output: `custom_finetuning/1.0.0`.
   - Include action/state/image statistics.

3. Patch MemoryVLA data loader.
   - Add VB bimanual dataset config.
   - Set `action_dim=20`.
   - Support two image streams or stitched image fallback.

4. Train smoke model.
   - 20-50 episodes.
   - Confirm overfit and action replay curves.

5. Add MemoryVLA bimanual deploy client.
   - Reuse `BimanualUmiEnv`.
   - Convert 20D chunks to env absolute 14D commands through
     `real_world.real_inference_util.get_real_umi_action`.
   - Add safety clamps.

6. Run real robot at low speed.
   - Log observation, raw action20, clamped action20, absolute env action14,
     and executed target pose.

7. Run memory ablation.
   - M0 no-memory vs M1 short-history vs M2 full-memory.

## File Layout

Recommended VB-VLA additions:

```text
docs/memoryvla_bimanual_architecture.md
policy/memoryvla_bimanual/
  __init__.py
  action_adapter.py
  schema.py
policy/scripts/convert_raw_to_memoryvla_bimanual_rlds.py
deploy_scripts/eval_real_memoryvla_bimanual_vb.py
```

Recommended MemoryVLA fork additions:

```text
memoryvla/data/vb_bimanual_rlds.py
memoryvla/configs/vb_bimanual.yaml
memoryvla/deploy/server_bimanual.py
```
