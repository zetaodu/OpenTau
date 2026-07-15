# RoboCasa GR1 OpenTau PI05 EEF Cotrain Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**目标：** 先跑通一个最小闭环：`RoboCasa GR1FixedLowerBody` 采集数据，转换成 LeRobot 20 维 EEF 数据集，用 OpenTau PI05 的 `ee_delta` 形式微调，再回到 RoboCasa 做 rollout 验证。这个闭环稳定后，再把 PH2D human 数据接进来，做 `PH2D human + RoboCasa GR1 robot` cotrain。

**架构：** 第一阶段只做 RoboCasa GR1 robot-only，不引入 human 数据，避免同时调试数据域差异、动作表示、rollout 控制三个变量。RoboCasa 数据统一转成 OpenTau 现在已经验证过的 20 维双手 EEF schema，然后复用现有 `ee_delta` stats、dataloader diagnosis、PI05 training 链路。第二阶段把 PH2D human episode 通过现有 MVM-DTW/H2R 时间对齐到 RoboCasa GR1 robot template，再做同 prompt、同 EEF 表示下的 cotrain。

**技术栈：** RoboCasa、robosuite、`GR1FixedLowerBody`、`WHOLE_BODY_MINK_IK`、LeRobot v2.1、OpenTau PI05、NumPy、pandas/parquet、pytest、`prepare_delta_action_stats.py`、MVM-DTW/H2R temporal alignment。

---

## 关键决策

- Robot 数据源：RoboCasa，自采 `GR1FixedLowerBody`。
- 第一个任务：`PickPlaceCounterToCabinet`。
- Human 数据源：第一版使用 PH2D，不先接 EgoDex。
- 第一阶段：只训练 RoboCasa GR1-only，确认数据、训练、rollout 都能跑。
- 动作表示：直接走 EEF，不先做 joint baseline；如果 EEF 卡住，再用 joint 做诊断。
- Canonical state/action：20 维，尽量对齐 PH2D 当前 20 维 schema。
- PI05 action representation：`ee_delta`。
- Pose slices：`[[0, 9], [10, 19]]`。
- Prompt：先用任务级 canonical response，追求语义相近，不追求物体完全一致。
- DWT：这里指当前项目里已有的 MVM-DTW/H2R temporal alignment 思路。

---

## 20 维 EEF Schema

RoboCasa GR1 和 PH2D human/robot 最终都要转成下面这个 20 维格式：

```text
0   left_x
1   left_y
2   left_z
3   left_rot6d_0
4   left_rot6d_1
5   left_rot6d_2
6   left_rot6d_3
7   left_rot6d_4
8   left_rot6d_5
9   left_gripper
10  right_x
11  right_y
12  right_z
13  right_rot6d_0
14  right_rot6d_1
15  right_rot6d_2
16  right_rot6d_3
17  right_rot6d_4
18  right_rot6d_5
19  right_gripper
```

`ee_delta` 只对两个 9D pose slice 做 delta：

```json
[[0, 9], [10, 19]]
```

也就是说：

- 左手 pose：`0:9`
- 左手 gripper：`9`，保持 absolute value
- 右手 pose：`10:19`
- 右手 gripper：`19`，保持 absolute value

这个格式很重要。后续 stats、dataloader、PI05 训练、rollout inverse 都依赖这个切片语义一致。

---

## 需要新增的文件

- Create: `/data/OpenTau/claude/robocasa/gr1_eef.py`
  - 20D EEF schema、rot6d 转换、finite/dim 检查、next-step target 构造。
- Create: `/data/OpenTau/tests/scripts/test_robocasa_gr1_eef.py`
  - 测试 20D vector、rot6d 转换、action target shift。
- Create: `/data/OpenTau/claude/robocasa/smoke_gr1_env.py`
  - 只读 smoke 脚本，检查 RoboCasa GR1 env reset/step/render、action_dim、arms、obs keys、EEF sites、gripper keys。
- Create: `/data/OpenTau/claude/robocasa/convert_gr1_hdf5_to_lerobot_eef.py`
  - 把 RoboCasa HDF5 demos 转成 OpenTau 友好的 LeRobot v2.1 EEF 数据集。
- Create: `/data/OpenTau/claude/robocasa/validate_gr1_lerobot_eef.py`
  - 检查转换后的 LeRobot root：features、parquet、video、20D state/action、NaN、prompt/source、ee_delta readiness。
- Create: `/data/OpenTau/configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json`
  - GR1-only PI05 训练配置。
- Create: `/data/OpenTau/configs/robocasa/train_ph2d_robocasa_gr1_pickplace_ee_delta_pi05.json`
  - PH2D + RoboCasa GR1 cotrain 配置。
- Create: `/data/OpenTau/claude/robocasa/rollout_pi05_gr1.py`
  - 加载 PI05 checkpoint，在 RoboCasa GR1 环境里做 rollout。
- Create: `/data/OpenTau/docs/robocasa_gr1_opentau_pi05_notes.md`
  - 给自己用的操作笔记，记录采集、转换、stats、diagnosis、training、rollout、cotrain 的命令。

---

## Phase 0：RoboCasa GR1 可行性 Smoke

### Task 0.1：确认安装、资产、GR1 环境能跑

- [x] 执行 RoboCasa 官方 offscreen demo：

```bash
cd /data/OpenTau/sim/robocasa
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
python -m robocasa.demos.demo_tasks --render_offscreen
```

- [x] 如果 `WHOLE_BODY_MINK_IK` 报缺依赖，先修 `mink`，然后重新跑。
- [x] 确认 `PickPlaceCounterToCabinet` 所需 assets 和 demo dataset 已经下载/接好。

备注：

- `demo_kitchen_scenes.py` 会 import `pynput`，服务器无 X server 时会因为 `DISPLAY=""` 失败。
- 当前 headless 服务器用 `demo_tasks --render_offscreen` 和自写 `smoke_gr1_env.py` 作为成功标准。
- 官方 demo 已保存 `/tmp/robocasa_demo_tasks/video_0.mp4`。

成功标准：

```text
RoboCasa env 可以创建或 reset。
GR1FixedLowerBody 可以加载。
没有 missing asset / missing XML 报错。
```

### Task 0.2：先写 20D EEF helper 的单元测试

**Files:**
- Create: `/data/OpenTau/tests/scripts/test_robocasa_gr1_eef.py`
- Create: `/data/OpenTau/claude/robocasa/gr1_eef.py`

- [x] 新增测试文件：

```python
#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path("/data/OpenTau/claude/robocasa/gr1_eef.py")


def load_module():
    spec = importlib.util.spec_from_file_location("gr1_eef", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_canonical_eef_vector_is_20d_and_finite():
    mod = load_module()
    vec = mod.canonical_eef_vector(
        left_xyz=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        left_rot_matrix=np.eye(3, dtype=np.float64),
        left_gripper=0.25,
        right_xyz=np.array([4.0, 5.0, 6.0], dtype=np.float64),
        right_rot_matrix=np.eye(3, dtype=np.float64),
        right_gripper=0.75,
    )
    assert vec.shape == (20,)
    assert np.isfinite(vec).all()
    assert vec[0:3].tolist() == [1.0, 2.0, 3.0]
    assert vec[9] == 0.25
    assert vec[10:13].tolist() == [4.0, 5.0, 6.0]
    assert vec[19] == 0.75


def test_rot6d_roundtrip_from_identity_is_valid_rotation():
    mod = load_module()
    rot6d = mod.matrix_to_rot6d(np.eye(3, dtype=np.float64))
    matrix = mod.rot6d_to_matrix(rot6d)
    assert rot6d.shape == (6,)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)


def test_next_step_targets_shift_and_repeat_last_frame():
    mod = load_module()
    states = np.arange(5 * 20, dtype=np.float32).reshape(5, 20)
    actions = mod.next_step_targets(states)
    assert actions.shape == states.shape
    assert np.array_equal(actions[0], states[1])
    assert np.array_equal(actions[3], states[4])
    assert np.array_equal(actions[4], states[4])
```

- [x] 先跑测试，确认失败原因是 helper 文件还没有实现：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python -m pytest tests/scripts/test_robocasa_gr1_eef.py -q
```

预期结果：

```text
测试失败，原因是 /data/OpenTau/claude/robocasa/gr1_eef.py 不存在或函数不存在。
```

### Task 0.3：实现 `gr1_eef.py`

- [x] 新增 `/data/OpenTau/claude/robocasa/gr1_eef.py`。
- [x] 公开以下常量：

```python
GR1_EEF_DIM = 20
GR1_EEF_POSE_SLICES = [(0, 9), (10, 19)]
GR1_EEF_FEATURE_NAMES = [
    "left_x",
    "left_y",
    "left_z",
    "left_rot6d_0",
    "left_rot6d_1",
    "left_rot6d_2",
    "left_rot6d_3",
    "left_rot6d_4",
    "left_rot6d_5",
    "left_gripper",
    "right_x",
    "right_y",
    "right_z",
    "right_rot6d_0",
    "right_rot6d_1",
    "right_rot6d_2",
    "right_rot6d_3",
    "right_rot6d_4",
    "right_rot6d_5",
    "right_gripper",
]
```

- [x] 公开以下函数：

```text
matrix_to_rot6d(matrix)
rot6d_to_matrix(rot6d)
quat_wxyz_to_matrix(quat)
quat_xyzw_to_matrix(quat)
canonical_eef_vector(left_xyz, left_rot_matrix, left_gripper, right_xyz, right_rot_matrix, right_gripper)
validate_canonical_eef(values, name="eef")
next_step_targets(states)
default_response_for_task(task_name)
```

- [x] `matrix_to_rot6d` 必须和当前 `prepare_delta_action_stats.py` 里的 rot6d 语义一致。
- [x] `validate_canonical_eef` 必须检查 final dim 等于 20，且所有值 finite。
- [x] `next_step_targets(states)` 必须返回 `states[t + 1]`，最后一帧重复最后 state。

- [x] 跑测试：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python -m pytest tests/scripts/test_robocasa_gr1_eef.py -q
```

成功标准：

```text
4 passed
```

### Task 0.4：新增 GR1 env smoke 脚本

**Files:**
- Create: `/data/OpenTau/claude/robocasa/smoke_gr1_env.py`

- [x] 脚本参数：

```text
--task PickPlaceCounterToCabinet
--robot GR1FixedLowerBody
--layout 1
--style 1
--steps 3
--offscreen
--camera-names robot0_agentview_left robot0_agentview_right robot0_eye_in_right_hand robot0_eye_in_left_hand
--camera-height 224
--camera-width 224
```

- [x] 脚本行为：
  - lazy import RoboCasa 和 robosuite，避免 import 阶段污染普通测试。
  - 创建 env，打开 offscreen render 和 camera obs。
  - reset env。
  - 打印 JSON summary：
    - `env.action_dim`
    - `env.robots[0].arms`
    - robot class
    - obs keys
    - 三路 camera image key 和 shape
    - EEF site id
    - left/right gripper 相关 obs keys
  - 用 zero action step `--steps` 次。
  - close env。

- [x] 执行：

```bash
cd /data/OpenTau
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
PYTHONPATH=/data/OpenTau/sim/robocasa:/data/OpenTau/sim/robosuite:$PYTHONPATH \
/data/OpenTau/.venv/bin/python claude/robocasa/smoke_gr1_env.py \
  --task PickPlaceCounterToCabinet \
  --robot GR1FixedLowerBody \
  --offscreen \
  --steps 3 \
  --output-json /tmp/gr1_fixed_smoke.json
```

成功标准：

```text
action_dim 能打印。
arms 包含 left 和 right。
obs 里能看到三路图像。
reset/step/render 不崩。
```

实测结果：

```text
GR1FixedLowerBody action_dim=24
arms=["right", "left"]
camera obs:
  robot0_agentview_left_image
  robot0_agentview_right_image
  robot0_eye_in_left_hand_image
  robot0_eye_in_right_hand_image
EEF obs:
  robot0_left_eef_pos / robot0_left_eef_quat
  robot0_right_eef_pos / robot0_right_eef_quat
```

### Task 0.5：兼容 RoboCasa fixed-base GR1 放置逻辑

**Files:**
- Update: `/data/OpenTau/sim/robocasa/robocasa/environments/kitchen/kitchen.py`

- [x] 复现 `GR1FixedLowerBody` reset 报错：

```text
ValueError: No "joint" with name mobilebase0_joint_mobile_yaw exists.
```

- [x] 确认原因：RoboCasa kitchen 默认用 `mobilebase0_joint_*` 放置机器人，但 `GR1FixedLowerBody` 没有 mobile base joints。
- [x] 新增 `robot_model_has_mobile_base_joints(robot_model)`。
- [x] mobile-base robot 保持原逻辑。
- [x] fixed-base robot 在 XML 编译前直接放到 anchor pose，reset 时不调用 `EnvUtils.set_robot_base()`。
- [x] 重新跑 `GR1FixedLowerBody` smoke 通过。

---

## Phase 1：GR1 EEF LeRobot 数据格式

### Task 1.1：固定转换后的数据字段

转换后的 LeRobot root 必须包含：

```text
observation.images.robot0_agentview_left
observation.images.robot0_agentview_right
observation.images.robot0_eye_in_hand
observation.state
action
response
source
alignment.has_real_image_start
```

字段语义：

- `observation.state`：当前帧 20D EEF。
- `action`：目标帧 20D EEF，初版用 `state[t + 1]`，最后一帧重复最后 state。
- `response`：任务级 canonical prompt。
- `source`：固定写 `"robocasa_gr1"`。
- `alignment.has_real_image_start`：robot 数据每行都写 `True`，后续和 PH2D strict sampler 对齐。

第一个任务的 response 固定为：

```text
pick the item from the counter and place it in the cabinet
```

### Task 1.2：新增 RoboCasa HDF5 -> LeRobot EEF converter

**Files:**
- Create: `/data/OpenTau/claude/robocasa/convert_gr1_hdf5_to_lerobot_eef.py`

- [ ] CLI 参数：

```text
--raw-dataset-path /path/to/demo.hdf5
--output-root /data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1
--task-name PickPlaceCounterToCabinet
--response "pick the item from the counter and place it in the cabinet"
--source robocasa_gr1
--robot-type GR1FixedLowerBody
--camera-names robot0_agentview_left robot0_agentview_right robot0_eye_in_hand
--camera-height 224
--camera-width 224
--overwrite
```

- [ ] EEF 提取逻辑：
  - 优先从 obs keys 读取 left/right EEF pos/quat。
  - 如果 obs 没有 EEF pose，就从 env 的 `sim.data.site_xpos` 和 `sim.data.site_xmat` 读取 `env.robots[0].eef_site_id` 对应 site。
  - rotation 转 rot6d 时使用 `gr1_eef.matrix_to_rot6d`。
  - 每一帧都用 `gr1_eef.validate_canonical_eef` 检查。

- [ ] 图像提取逻辑：
  - 对每个 camera name 读取 `<camera_name>_image`。
  - 输出 RGB video。
  - 第一版统一 `224x224`。

- [ ] metadata 要求：
  - `meta/info.json` 里尽量写 `control_mode="ee"`。
  - `observation.state` 和 `action` feature names 使用 `GR1_EEF_FEATURE_NAMES`。
  - robot 数据所有行 `alignment.has_real_image_start=True`。

- [ ] 转换命令：

```bash
cd /data/OpenTau
PYTHONPATH=/data/OpenTau/sim/robocasa:/data/OpenTau/sim/robosuite:$PYTHONPATH \
/data/OpenTau/.venv/bin/python claude/robocasa/convert_gr1_hdf5_to_lerobot_eef.py \
  --raw-dataset-path /data/robocasa/duzetao/raw/gr1_pickplace_counter_to_cabinet_v1/demo.hdf5 \
  --output-root /data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1 \
  --task-name PickPlaceCounterToCabinet \
  --response "pick the item from the counter and place it in the cabinet" \
  --source robocasa_gr1 \
  --robot-type GR1FixedLowerBody \
  --overwrite
```

成功标准：

```text
meta/info.json 存在。
meta/episodes.jsonl 存在。
parquet 里有 20D observation.state 和 20D action。
三路视频可以找到。
response/source 存在。
```

---

## Phase 2：GR1 Demo 采集

### Task 2.1：先采 5 条成功轨迹

- [ ] 先用 keyboard：

```bash
cd /data/OpenTau/sim/robocasa
PYTHONPATH=/data/OpenTau/sim/robocasa:/data/OpenTau/sim/robosuite:$PYTHONPATH \
python robocasa/scripts/collect_demos.py \
  --environment PickPlaceCounterToCabinet \
  --robots GR1FixedLowerBody \
  --controller WHOLE_BODY_MINK_IK \
  --device keyboard \
  --layout 1 \
  --style 1
```

- [ ] 如果 SpaceMouse 可用，优先用：

```bash
cd /data/OpenTau/sim/robocasa
PYTHONPATH=/data/OpenTau/sim/robocasa:/data/OpenTau/sim/robosuite:$PYTHONPATH \
python robocasa/scripts/collect_demos.py \
  --environment PickPlaceCounterToCabinet \
  --robots GR1FixedLowerBody \
  --controller WHOLE_BODY_MINK_IK \
  --device spacemouse \
  --layout 1 \
  --style 1
```

- [ ] 第一批只保留 successful demos。
- [ ] 原始 HDF5 建议放到：

```text
/data/robocasa/duzetao/raw/gr1_pickplace_counter_to_cabinet_v1/
```

成功标准：

```text
至少 5 条 successful demos。
RoboCasa 能 reset/replay 对应 HDF5。
没有 missing XML / missing asset。
```

### Task 2.2：转换 5 条 demos

- [ ] 用 Phase 1 converter 转换。
- [ ] 输出到：

```text
/data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1
```

---

## Phase 3：GR1 数据集验证和 ee_delta stats

### Task 3.1：新增数据集验证脚本

**Files:**
- Create: `/data/OpenTau/claude/robocasa/validate_gr1_lerobot_eef.py`

- [ ] CLI 参数：

```text
--root /data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1
--max-episodes 5
--check-videos
```

- [ ] 检查项：
  - `meta/info.json` 存在。
  - features 里有三路 image、`observation.state`、`action`、`response`、`source`。
  - sampled `observation.state` final dim 是 20。
  - sampled `action` final dim 是 20。
  - state/action 全部 finite。
  - `response` 非空。
  - `source == "robocasa_gr1"`。
  - `alignment.has_real_image_start` 存在；如果不存在，validator 明确打印 robot rows 将被视为 all valid starts。
  - video 文件存在，并且至少能读第一帧。

- [ ] 执行：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python claude/robocasa/validate_gr1_lerobot_eef.py \
  --root /data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1 \
  --max-episodes 5 \
  --check-videos
```

成功标准：

```text
state/action dim: 20
finite ratio: 1.0
videos readable
response/source 正常
```

### Task 3.2：生成 GR1 ee_delta stats root

- [ ] 执行：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python src/opentau/scripts/prepare_delta_action_stats.py \
  --src-root /data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1 \
  --dst-root /data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1_ee_delta_action_stats \
  --delta-mode ee_delta \
  --pose-slices 0:9,10:19 \
  --chunk-size 50 \
  --overwrite
```

成功标准：

```text
/data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1_ee_delta_action_stats/meta/stats.json 存在。
action stats 是基于 ee_delta targets 计算的。
```

---

## Phase 4：GR1-only PI05 训练

### Task 4.1：新增 GR1-only PI05 config

**Files:**
- Create: `/data/OpenTau/configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json`

- [ ] 从当前已经能跑通的 PH2D PI05 config 复制训练字段，只改 dataset root、feature mapping、job name。
- [ ] dataset root 指向：

```text
/data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1_ee_delta_action_stats
```

- [ ] feature mapping 使用：

```json
{
  "camera0": "observation.images.robot0_agentview_left",
  "camera1": "observation.images.robot0_agentview_right",
  "camera2": "observation.images.robot0_eye_in_hand",
  "state": "observation.state",
  "actions": "action",
  "prompt": "response",
  "response": "response"
}
```

- [ ] policy 关键字段必须包含：

```json
{
  "type": "pi05",
  "num_cams": 3,
  "max_state_dim": 32,
  "max_action_dim": 32,
  "action_representation": "ee_delta",
  "action_delta_pose_slices": [[0, 9], [10, 19]],
  "action_chunk_size": 50,
  "n_action_steps": 50,
  "predict_response": true
}
```

### Task 4.2：跑 dataloader/action normalization 诊断

- [ ] 执行：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES= \
/data/OpenTau/.venv/bin/python claude/ph2d/diagnose_dataloader_action_normalization.py \
  --config configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json \
  --samples-per-dataset 8
```

成功标准：

```text
normalized actions real timesteps mean_sq 大致在 0.5 到 2.0 附近。
没有 NaN/Inf。
max absolute z 不应该长期巨大。
```

如果 mean_sq 是几十或几百，按这个顺序查：

```text
1. config 是否指向 ee_delta stats root，而不是原始 root。
2. pose slices 是否严格是 [[0,9],[10,19]]。
3. state/action 是否都是同 frame、同语义的 20D EEF。
4. action[t] 是否是 target EEF pose，而不是 raw controller action。
5. gripper 维度是否被错误放进 pose slice。
```

### Task 4.3：1k step GR1-only training smoke

- [ ] 小 batch、短训练、频繁保存：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0 \
/data/OpenTau/.venv/bin/python src/opentau/scripts/train.py \
  --config configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json \
  --steps 1000 \
  --save-freq 500 \
  --log-freq 20
```

成功标准：

```text
debug normalized action stats 正常。
mse_loss 不爆炸。
grad_norm 不长期异常。
checkpoint 000500 和 001000 能保存。
```

### Task 4.4：扩大 GR1-only 数据和训练步数

- [ ] demos 从 5 条增加到 20 条以上。
- [ ] 重新转换 LeRobot root。
- [ ] 重新生成 ee_delta stats root。
- [ ] 重新跑 dataloader diagnosis。
- [ ] 训练到 5k/10k：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0 \
/data/OpenTau/.venv/bin/python src/opentau/scripts/train.py \
  --config configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json \
  --steps 10000 \
  --save-freq 5000 \
  --log-freq 50
```

---

## Phase 5：RoboCasa Rollout 推理

### Task 5.1：新增 PI05 GR1 rollout 脚本

**Files:**
- Create: `/data/OpenTau/claude/robocasa/rollout_pi05_gr1.py`

- [ ] CLI 参数：

```text
--config configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json
--checkpoint /path/to/checkpoints/010000
--task PickPlaceCounterToCabinet
--robot GR1FixedLowerBody
--layout 1
--style 1
--horizon 400
--num-rollouts 5
--video-dir /data/OpenTau/outputs/robocasa_gr1_rollouts
--seed 0
```

- [ ] 每一步做这些事：
  - reset RoboCasa env。
  - 读取三路 RGB 图像。
  - 提取当前 20D GR1 EEF state。
  - 调 PI05 policy action sampling。
  - 取第一个 predicted action step。
  - 对 `ee_delta` 做 inverse，得到 absolute EEF target。
  - 把 absolute EEF target 转成 GR1 controller action vector。
  - `env.step(action)`。
  - 保存视频帧。

- [ ] 先跑 dry-run：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0 \
/data/OpenTau/.venv/bin/python claude/robocasa/rollout_pi05_gr1.py \
  --config configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json \
  --checkpoint /data/OpenTau/outputs/train/ACTUAL_RUN/checkpoints/001000 \
  --task PickPlaceCounterToCabinet \
  --robot GR1FixedLowerBody \
  --dry-run-one-batch
```

成功标准：

```text
policy action shape 正确。
inverse action 全部 finite。
controller action dim 等于 env.action_dim。
```

### Task 5.2：在线 rollout

- [ ] 执行：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0 \
/data/OpenTau/.venv/bin/python claude/robocasa/rollout_pi05_gr1.py \
  --config configs/robocasa/train_robocasa_gr1_pickplace_ee_delta_pi05.json \
  --checkpoint /data/OpenTau/outputs/train/ACTUAL_RUN/checkpoints/010000 \
  --task PickPlaceCounterToCabinet \
  --robot GR1FixedLowerBody \
  --horizon 400 \
  --num-rollouts 5 \
  --video-dir /data/OpenTau/outputs/robocasa_gr1_rollouts
```

成功标准：

```text
env 不崩。
action 不 NaN。
视频能保存。
手臂运动方向合理。
在训练 scene 上至少出现部分 pick/place 行为。
```

---

## Phase 6：PH2D + RoboCasa Cotrain 数据统一

### Task 6.1：RoboCasa GR1 robot 数据要求

RoboCasa 侧必须满足：

```text
20D observation.state
20D action
same-style response
source="robocasa_gr1"
alignment.has_real_image_start=True for all rows
ee_delta stats generated with pose slices [[0,9],[10,19]]
```

### Task 6.2：PH2D human 数据要求

PH2D 侧复用现有链路：

```text
/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats
```

PH2D 数据必须满足：

```text
20D observation.state
20D action
response 已 canonicalize 到任务级文本
source 能区分 human
alignment.has_real_image_start 存在
```

PH2D dataset config 里必须使用：

```json
"sample_start_mask_key": "alignment.has_real_image_start"
```

### Task 6.3：Prompt 语义配对

第一版只做简单语义配对：

```text
PH2D pick_cube 或相近 pick task
RoboCasa PickPlaceCounterToCabinet
canonical response:
pick the item from the counter and place it in the cabinet
```

第一版不要纠结物体名字完全一致。目标是让 task-level semantics 和 EEF action chunk geometry 尽量兼容。

### Task 6.4：MVM-DTW/H2R 时间对齐

- [ ] RoboCasa GR1 robot episode 作为 robot template。
- [ ] PH2D human episode 对齐到 RoboCasa robot target length。
- [ ] 保留这些 metadata：

```text
alignment.source_frame_float
alignment.source_frame_nearest
alignment.has_real_image_start
alignment.target_length
alignment.target_robot_episode
alignment.method
```

- [ ] 图像使用 nearest real frame。
- [ ] 训练 start 只从 `alignment.has_real_image_start=True` 的行开始。
- [ ] action chunk 可以继续进入 resampled rows。

### Task 6.5：新增 cotrain config

**Files:**
- Create: `/data/OpenTau/configs/robocasa/train_ph2d_robocasa_gr1_pickplace_ee_delta_pi05.json`

- [ ] 从当前稳定 PH2D config 复制所有训练字段，只改 dataset roots、feature mappings、weights、job name。
- [ ] dataset mixture 结构：

```json
{
  "dataset_mixture": {
    "datasets": [
      {
        "repo_id": "duzetao/ph2d_human_h2r_mvm10_global_response",
        "root": "/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats",
        "sample_start_mask_key": "alignment.has_real_image_start"
      },
      {
        "repo_id": "duzetao/robocasa_gr1_pickplace_counter_to_cabinet_eef_v1",
        "root": "/data/robocasa/duzetao/gr1_pickplace_counter_to_cabinet_eef_v1_ee_delta_action_stats"
      }
    ],
    "weights": [0.5, 0.5]
  },
  "policy": {
    "action_representation": "ee_delta",
    "action_delta_pose_slices": [[0, 9], [10, 19]],
    "max_state_dim": 32,
    "max_action_dim": 32,
    "num_cams": 3,
    "predict_response": true
  }
}
```

---

## Phase 7：Cotrain 诊断

### Task 7.1：Normalization diagnosis

- [ ] 执行：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES= \
/data/OpenTau/.venv/bin/python claude/ph2d/diagnose_dataloader_action_normalization.py \
  --config configs/robocasa/train_ph2d_robocasa_gr1_pickplace_ee_delta_pi05.json \
  --samples-per-dataset 16
```

成功标准：

```text
PH2D normalized action mean_sq 大致在 0.5 到 2。
RoboCasa normalized action mean_sq 大致在 0.5 到 2。
combined normalized action mean_sq 不应该远大于 1。
没有某个 gripper/rot dim 在 top normalized-MSE dims 里异常爆炸。
```

### Task 7.2：Embedding 可视化

可视化标签：

```text
source: ph2d_human vs robocasa_gr1
group: response
checkpoint: 1k, 5k, 10k
```

判断标准：

```text
不要只看全局 t-SNE 是否混合。
主指标：同一个 response/task group 内，human 和 robot feature 是否更接近。
次指标：全局 source separation 是否下降，同时 task clusters 没被破坏。
```

输出目录建议：

```text
/data/OpenTau/outputs/robocasa_ph2d_cotrain_step001000_embedding/
/data/OpenTau/outputs/robocasa_ph2d_cotrain_step005000_embedding/
/data/OpenTau/outputs/robocasa_ph2d_cotrain_step010000_embedding/
```

### Task 7.3：Cotrain 训练 smoke

- [ ] 1k smoke：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0 \
/data/OpenTau/.venv/bin/python src/opentau/scripts/train.py \
  --config configs/robocasa/train_ph2d_robocasa_gr1_pickplace_ee_delta_pi05.json \
  --steps 1000 \
  --save-freq 1000 \
  --log-freq 20
```

- [ ] 5k checkpoint 做 embedding visualization。
- [ ] 10k checkpoint 做 rollout 和 embedding comparison。

成功标准：

```text
mse_loss 稳定。
ce_loss 稳定。
grad_norm 不异常。
RoboCasa rollout 仍然能合理运动。
同 response 内 human/robot embedding proximity 有改善。
```

---

## 测试计划

### Unit Tests

- [ ] `gr1_eef.py` 输出固定 20D vector。
- [ ] rot matrix -> rot6d -> rot matrix 后仍是 finite orthonormal rotation。
- [ ] `next_step_targets` 正确 shift 一帧，并重复最后一帧。
- [ ] converter 遇到非 20D state/action 会报错。
- [ ] converter 遇到 NaN/Inf state/action 会报错。
- [ ] validator 能发现缺失 camera feature。
- [ ] `prepare_delta_action_stats.py` 可以在 20D dual-pose slices 上运行。

### Smoke Tests

- [ ] RoboCasa GR1 env reset/step/render。
- [ ] 5-demo GR1 LeRobot dataset 可以加载。
- [ ] OpenTau dataloader 可以取一个 batch。
- [ ] PI05 forward 一个 batch 不 OOM、不 NaN。

### Training Tests

- [ ] 1k GR1-only checkpoint 能保存。
- [ ] 1k GR1-only checkpoint 能 reload。
- [ ] rollout script 能生成至少一个 mp4。

### Cotrain Tests

- [ ] PH2D + RoboCasa dataloader mixture weights 正确。
- [ ] `response` canonical label 可以配对预期 task group。
- [ ] combined action normalization 不爆炸。
- [ ] 5k checkpoint embedding visualization 使用比之前 200 点更多的样本。

---

## 推荐执行顺序

1. 实现 `gr1_eef.py` 和 unit tests。
2. 实现并运行 `smoke_gr1_env.py`。
3. 采 5 条 successful GR1 demos。
4. 实现 converter，转换 5 条 demos。
5. 实现 validator，验证转换后的 LeRobot root。
6. 生成 `ee_delta` stats root。
7. 新增 GR1-only PI05 config。
8. 跑 dataloader normalization diagnosis。
9. 训练 1k GR1-only。
10. 实现 rollout dry-run 和 online rollout。
11. 把 GR1 demos 扩到 20 条以上，训练 5k/10k。
12. 构建 PH2D + RoboCasa cotrain config。
13. 跑 cotrain normalization diagnosis。
14. 训练 cotrain 1k/5k/10k。
15. 比较不同 checkpoint 的 rollout 和 embedding visualization。

---

## Fallback 规则

- 如果 GR1 `WHOLE_BODY_MINK_IK` 因缺依赖失败，先修 `mink`，不要急着改 action schema。
- 如果 GR1 EEF controller 不稳定，但 env 能跑，先保持 20D 数据 schema 不变，单独调 controller-action conversion。
- 如果 `ee_delta` stats 异常，先查 stats root 和 pose slices，再考虑训练超参。
- 如果 EEF rollout 一直不稳定，但数据、stats、训练都正常，再加 joint-action diagnostic branch 用来隔离 controller 问题。
- 如果 PH2D + RoboCasa combined normalization 爆炸，先分别诊断 PH2D 和 RoboCasa，再改 mixture weights。

---

## 实现时必须确认的问题

- RoboCasa GR1 的 left/right EEF pose obs key 名字可能和 PandaOmron 不一样，必须用 `smoke_gr1_env.py` 实测。
- GR1 controller action vector layout 必须从实际 controller config 和 env.action_dim 确认后，再实现 `rollout_pi05_gr1.py` 的 action adapter。
- World-frame EEF 和 base-frame EEF 必须在 state/action/stats/rollout 里保持一致。`GR1FixedLowerBody` 用 world frame 可能能训练，但 rollout controller 大概率需要 base-frame target。
- 如果 RoboCasa HDF5 只保存 simulator states 和 raw controller actions，converter 应该通过 replay simulator states 重建 EEF state/action，不要直接把 raw controller action 当 OpenTau action。
