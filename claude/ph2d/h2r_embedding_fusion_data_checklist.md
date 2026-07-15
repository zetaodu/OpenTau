# PH2D H2R Embedding 融合数据检查清单

目标：重新处理 PH2D 数据前，明确 human/robot 的 VLM 最后层特征要融合，需要哪些数据与监督条件。当前实验表明，6B global response 训练会让 source silhouette 下降，但 source acc 仍为 1.0，说明 human/robot 表征靠近了但没有真正混合。

## 融合需要的核心条件

### 1. 预训练底座足够多样

H2R 论文的核心结论是：human-to-robot transfer 依赖足够多样的 VLA 预训练。底座最好已经见过多场景、多物体、多任务、多视角、多机器人 embodiment。否则模型容易把 human hand 和 robot hand 当作两个视觉域分别拟合。

### 2. human/robot 任务语义共享

prompt 和 response/subtask 应尽量表达同一个任务语义。当前 PH2D pick cube 中：

```text
human prompt: pick a colorful toy cube with the right hand and place it in the plastic bin
robot prompt: pick a pink cube with the right hand and place it in the plastic bin
shared response: pick a cube with the right hand and place it in the plastic bin
```

这比完全不同的语言好，但整段 episode 使用同一句 response 太粗。更好的方式是阶段级 subtask，例如：

```text
reach the cube
grasp the cube
move the cube above the bin
release the cube into the bin
```

human 和 robot 在同一阶段应使用同一句 subtask。

### 3. 图像输入减少 source shortcut

如果 human/robot 图像差异太明显，模型会用外观直接判断 source。需要检查：

```text
相机视角是否接近
RGB 顺序是否正确
裁剪和 resize 是否一致
物体位置和任务环境是否类似
human/robot 是否都有足够多样的场景
```

### 4. action 语义必须一致

这是当前最重要的风险点。理想情况是 human/robot action 表达同一种低层控制语义，例如都表示 right end-effector next pose、delta pose 或 future pose chunk。

当前检查发现：

```text
20 维格式:
[0:3]    left hand xyz
[10:13]  right hand xyz
```

pick cube 是 right hand 任务，所以应重点看 `action[:, 10:13]`。

已有诊断结果：

```text
source  action-state dist mean  action step mean  best lag  best lag dist mean
human   0.00591                 0.00595           1.00      0.00000
robot   0.07407                 0.00295           6.25      0.07255
```

解释：

```text
human action[t] 基本等于 state[t+1]，像下一帧右手状态。
robot action[t] 和 state[t+k] 仍有稳定偏移，best lag 也不能消除。
```

这说明 human/robot action 语义可能不一致。如果不修正，FAST CE 和 flow matching MSE 会给两类数据不同的低层监督，可能阻碍 embedding 融合。

### 5. VLM CE 监督要依赖视觉状态

如果 response 对整段 episode 固定，模型可能只靠 prompt 预测 response，而不需要理解当前视觉阶段。更好的 response/subtask 应该随帧变化，并依赖当前图像状态。

### 6. FAST token 不应变成 source label

FAST token 从 action chunk 离散化而来。如果 human/robot action 分布、坐标系、时间对齐或 gripper 定义不同，FAST token 本身会暴露 source identity。训练为了预测 FAST token，就会保留 human/robot 差异。

需要检查：

```text
坐标系一致
action 表示一致
单位/尺度一致
时间 offset 一致
right/left hand 选择一致
gripper 定义一致
action chunk 语义一致
```

### 7. flow matching 对 VLM 融合帮助有限

PI05 中 continuous action expert 的 flow matching MSE 主要训练 action expert。VLM 表征更直接受 response CE 和 FAST CE 影响。因此，如果目标是 VLM final feature 融合，重点应放在：

```text
shared response/subtask 是否有效
FAST action token 是否语义一致
VLM 是否被迫用共享语义解释 human/robot 图像
```

### 8. 采样要平衡

训练时应尽量保持：

```text
human/robot 50/50
同一任务
同一阶段比例接近
相近的物体和场景分布
```

否则模型可能学到“某些阶段只来自 human，某些阶段只来自 robot”。

## 当前 PH2D 6B 实验判断

优点：

```text
human/robot 50/50
同一 pick_cube 粗任务
response 语言统一
训练越久 source silhouette 持续下降
```

瓶颈：

```text
global response 太粗，不是阶段级
human/robot action 语义可能不一致
图像域差异强
FAST token 很可能 source-specific
source acc 仍为 1.0
```

当前现象合理：

```text
embedding 被拉近了一点，但没有真正混合。
```

## 重新处理数据时优先做的事

1. 在本地源 HDF5 上检查 `state` 和 `action` 的语义，尤其是 right hand xyz。
2. 确认 human/robot action 是否都表示相同含义，例如 next pose 或 delta pose。
3. 如果 robot action 有固定 offset，追溯转换前的 robot action 定义，不要只在 LeRobot 层面修补。
4. 重新生成 20 维数据后，再画 `action[:, 10:13]` 和 `state[:, 10:13]` 的 3D 轨迹。
5. 确认 `action[t]` 与 `state[t+k]` 的 lag 关系在 human/robot 中一致。
6. 尽量补阶段级 response/subtask，而不是整段固定 response。
7. 重新训练 6B/6C 后，继续用 source silhouette、source acc、t-SNE 和 trajectory plot 评估。

## 相关脚本和输出

```text
claude/ph2d/convert_ph2d_to_lerobot.py
claude/ph2d/convert_dataset_v30_to_v21.py
claude/ph2d/plot_pick_cube_actions_3d.py
outputs/ph2d_pick_cube_v21/action_3d_check/
```

