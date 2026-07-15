# PH2D Pick Cube H2R 实验任务日志

目标：在 PH2D 的 `pick_cube` 单任务上做一个可控的人到机器人实验，比较 PI05 base、robot-only 微调、human+robot 50/50 微调之后，VLM embedding 是否变得更不依赖 embodiment。

数据路径：

```text
/data/ph2d/duzetao/ph2d_20dim_v21
```

当前任务：

```text
coarse_task = pick_cube
```

## 状态说明

- `[x]` 已完成并检查过
- `[ ]` 还没开始
- `[~]` 正在进行
- `[?]` 阻塞、待定，或者先故意放着

## 当前存档点

目前已经确认：

- `[x]` 你已经看过 RGB、任务标签、human/robot 画面，视觉 sanity check 通过。
- `[x]` `pick_cube` 的 episode-level split 已经在 `claude/ph2d_v21/ph2d_splits_h2r.json` 里。
- `[x]` PI05 base 的 `pick_cube` embedding baseline 已经在 `outputs/ph2d_pick_cube_v21/base_first200/`。
- `[x]` robot-only 和 human+robot 50/50 两个训练配置已经生成。
- `[x]` OpenTau dataset loader 已经兼容 `{episode_chunk}` 和 `{chunk_index}` 两种路径模板。
- `[x]` 两个训练配置都能通过 dataset factory 初始化，并且 train/test 没有 episode 泄漏。
- `[x]` 2026-05-05 的 `13-58-00_pi05_ph2d_pick_cube_h2r_50_50_global_response` 已训练到 step 5000 和 20000，但保存配置显示 `policy.predict_response=false`，所以这次结果应归档为 6A action-only H2R，而不是真正的 6B response CE。
- `[x]` 2026-05-06 的 `07-02-15_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/005000` 已确认 `policy.predict_response=true`，是第一个真正的 6B global response CE checkpoint。

## 任务 0：数据完整性

- `[x]` 确认 PH2D v21 数据目录存在。

```bash
ls /data/ph2d/duzetao/ph2d_20dim_v21/{data,meta,videos}
```

- `[x]` 确认 source metadata 存在。

```bash
ls /data/ph2d/duzetao/ph2d_20dim_v21/meta/ph2d_episode_sources.json
```

- `[x]` 确认 chunk metadata 可用。

当前数据所有 episode 都在 `chunk-000` 下；`meta/info.json` 里 `chunks_size=10000`，所以所有 episode index 都会映射到 `chunk-000`。

## 任务 1：生成实验用 sidecar metadata

- `[x]` 生成 PH2D sidecar 文件。

```bash
cd /data/OpenTau
.venv/bin/python claude/ph2d/build_h2r_artifacts.py \
  --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21 \
  --output_dir claude/ph2d_v21
```

预期输出：

```text
claude/ph2d_v21/ph2d_manifest.csv
claude/ph2d_v21/ph2d_splits_h2r.json
claude/ph2d_v21/ph2d_task_groups.json
```

## 任务 2：视觉 sanity check

- `[x]` 跑过 smoke embedding extraction 和 sample sheets。
- `[x]` 确认 RGB、任务标签、human 图像、robot 图像看起来正常。

重点查看：

```text
outputs/ph2d_h2r_v21_smoke/sample_sheets/index.html
```

## 任务 2.5：Action 3D sanity check

- `[x]` 检查 `pick_cube` 源数据中的右手 action 轨迹。

脚本：

```text
claude/ph2d/plot_pick_cube_actions_3d.py
```

运行命令：

```bash
cd /data/OpenTau
.venv/bin/python claude/ph2d/plot_pick_cube_actions_3d.py \
  --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21 \
  --manifest claude/ph2d_v21/ph2d_manifest.csv \
  --coarse_task pick_cube \
  --sources human robot \
  --episodes_per_source 8 \
  --hand right \
  --output_dir outputs/ph2d_pick_cube_v21/action_3d_check
```

输出：

```text
outputs/ph2d_pick_cube_v21/action_3d_check/
  action_xyz_3d_by_source.png
  action_xyz_projections.png
  state_xyz_3d_by_source.png
  action_minus_state_xyz.png
  action_trajectory_summary.csv
  action_trajectory_diagnostics.txt
  selected_episodes.csv
```

重点结论：

```text
20 维格式中 right hand xyz = action[:, 10:13]，不是 action[:, 0:3]。
坐标系是 OpenCV camera frame: x=right, y=down, z=forward。
```

诊断结果：

```text
source  action-state dist mean  action step mean  best lag  best lag dist mean
human   0.00591                 0.00595           1.00      0.00000
robot   0.07407                 0.00295           6.25      0.07255
```

当前判断：

```text
human 的 action[t] 基本等于 state[t+1]，像是下一帧右手状态。
robot 的 action[t] 和 state[t+k] 之间仍有稳定偏移，best lag 也不能消除。
这说明 human/robot action 语义可能不完全一致，后续训练中 FAST CE/MSE 会给两类数据不同的低层监督。
这可能是 6B global response 只能降低 silhouette、但 source acc 仍为 1.0 的重要原因之一。
```

## 任务 3：Pick Cube Base Baseline

- `[x]` 在 held-out `pick_cube` 测试 episode 上跑 PI05 base embedding。

重点查看：

```text
outputs/ph2d_pick_cube_v21/base_first200/embedding_diagnostics.txt
outputs/ph2d_pick_cube_v21/base_first200/tsne_by_source.png
```

判断方式：

```text
如果 base 的 source acc 很高，说明训练前 human/robot 域差异很明显。
```

## 任务 3.5：Pick Cube Base Dense 轨迹可视化

- `[x]` 重新从 PI05 base 模型抽取 dense trajectory embedding。

说明：

```text
这一步不复用任务 3 的随机采样 embeddings.npz。
它会选 human/robot 各 4 条 held-out pick_cube episode，
每条 episode 均匀抽 40 帧，重新跑 PI05 VLM embedding，
然后按 episode/frame 顺序连线画轨迹。
```

运行命令：

```bash
cd /data/OpenTau
.venv/bin/python claude/ph2d/extract_dense_trajectory_embeddings.py \
  --checkpoint /data/TensorAuto_pi05_base \
  --normalization_checkpoint /data/OpenTau/outputs/train/2026-03-19/15-20-10_pi05/checkpoints/0036000 \
  --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21 \
  --repo_id duzetao/ph2d_20dim_v21_video \
  --manifest claude/ph2d_v21/ph2d_manifest.csv \
  --split_file claude/ph2d_v21/ph2d_splits_h2r.json \
  --split_name test_shared \
  --filter_source human robot \
  --filter_coarse_task pick_cube \
  --max_episodes_per_source 4 \
  --frames_per_episode 40 \
  --min_frames 40 \
  --batch_size 4 \
  --pool_mode first200 \
  --method both \
  --perplexity 30 \
  --output_dir outputs/ph2d_pick_cube_v21/base_dense_trajectory_first200
```

输出文件：

```text
outputs/ph2d_pick_cube_v21/base_dense_trajectory_first200/
  dense_trajectory_embeddings.npz
  dense_trajectory_pca_by_source.png
  dense_trajectory_pca_by_time.png
  dense_trajectory_tsne_by_source.png
  dense_trajectory_tsne_by_time.png
  trajectory_summary.csv
  trajectory_diagnostics.txt
```

当前结果：

```text
selected episodes: 8
human episodes: 4
robot episodes: 4
frames per episode: 40
embeddings: 320 x 2048
```

查看方式：

```text
先看 dense_trajectory_pca_by_source.png：
  更适合看每条 episode 是否形成连续轨迹。

再看 dense_trajectory_tsne_by_source.png：
  更适合看局部聚类，但不要过度解释全局距离。

方块是 episode 起点，X 是 episode 终点。
```

## 任务 4：训练配置

- `[x]` 生成 robot-only 和 human+robot 50/50 两个配置。

```bash
cd /data/OpenTau
.venv/bin/python claude/ph2d/write_pick_cube_train_configs.py
```

输出文件：

```text
configs/ph2d/train_pick_cube_robot_only_pi05.json
configs/ph2d/train_pick_cube_h2r_50_50_pi05.json
configs/ph2d/train_pick_cube_config_summary.json
```

已确认的 split：

```text
robot-only:
  robot train episodes: 86

human+robot 50/50:
  human train episodes: 46
  robot train episodes: 86

held-out test overlap:
  0 episodes
```

## 任务 5：Robot-Only 训练

- `[ ]` 启动 robot-only 训练。

```bash
cd /data/OpenTau
opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --policy.path=/data/TensorAuto_pi05_base \
  --config_path configs/ph2d/train_pick_cube_robot_only_pi05.json
```

预期 checkpoint：

```text
5000
10000
15000
20000
```

完成标准：

```text
至少训练到 checkpoint 5000，并且没有 data loading error 或 loss NaN。
```

预期训练输出：

```text
outputs/train/YYYY-MM-DD/HH-MM-SS_pi05_ph2d_pick_cube_robot_only/
  train_config.json
  checkpoints/005000/
  checkpoints/010000/
  checkpoints/015000/
  checkpoints/020000/
```

预期训练现象：

```text
1. 日志里持续出现 Training/Loss、Training/MSE Loss、Training/CE Loss。
2. loss 可以有波动，但不能变成 nan 或 inf。
3. dataloader 不应该再报 chunk/path/parquet/video 找不到。
4. 这个模型只是 robot-only 对照组，不要求 human/robot embedding 混合。
5. 后续 held-out 可视化里，robot-only 的 source acc 可能仍然很高，这是正常的 baseline。
```

如果出现下面情况，标记为 `[?]` 并先停下来分析：

```text
FileNotFoundError
KeyError: chunk_index / episode_chunk
loss = nan / inf
CUDA OOM
checkpoint 5000 没有保存出来
```

## 任务 6：Human+Robot 50/50 训练总览

当前 PH2D 还没有现成的 coarse stage / subtask 标签，所以这里拆成三条主线和一个辅助消融：

- `[ ]` 任务 6A：先跑动作版 Human+Robot 50/50，保持当前配置不变，只用 `MSE + FAST CE`。
- `[ ]` 任务 6B：跑全局 response 版 Human+Robot 50/50，每一帧使用同一句 canonical response，监督是 `MSE + FAST CE + global response CE`。
- `[ ]` 任务 6B-canonical-prompt：在 6B 基础上，让训练输入 `prompt` 也读取同一句 canonical `response`，用于快速检查原始 prompt 差异是否影响融合。
- `[?]` 任务 6C：跑阶段 response 版 Human+Robot 50/50，每一帧或每一段使用阶段级 response，监督是 `MSE + FAST CE + phase response CE`。
- `[ ]` 任务 6D：跑 PH2D all shared-task action-only，扩大任务多样性但不加 response CE。
- `[ ]` 任务 6E：跑 PH2D all shared-task global-response，扩大任务多样性并加任务级 response CE。

判断逻辑：

```text
6A 回答：只靠动作监督，human/robot embedding 会不会自然靠近？
6B 回答：加一个共同的任务级语言目标，embedding 会不会比 6A 更靠近？
6B-canonical-prompt 回答：训练时把输入 prompt 也统一，是否能进一步降低 source 分离？
6C 回答：加阶段级语言目标后，trajectory manifold 会不会更像 H2R 论文？
6D 回答：只扩大 PH2D 多任务多样性，不加 response CE，embedding 会不会更靠近？
6E 回答：扩大 PH2D 多任务多样性 + canonical response CE，是否比 pick_cube-only 更接近 H2R 图 5？
```

## 任务 6A：Human+Robot 50/50 Action-Only

- `[x]` 训练完成一次 human+robot 50/50 action-only。

实际 checkpoint：

```text
/data/OpenTau/outputs/train/2026-05-05/13-58-00_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/005000/005000
/data/OpenTau/outputs/train/2026-05-05/13-58-00_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/020000/020000
```

说明：

```text
这次 run 名字里虽然有 global_response，但 checkpoint 里的 train_config.json 显示：
policy.predict_response=false

原因是启动命令使用了 --policy.path=/data/TensorAuto_pi05_base，
OpenTau 会用这个 path 里的 policy config 覆盖训练配置中的 policy 字段，
导致 predict_response=true 没有生效。

因此这次结果等价于 action-only H2R 50/50，可作为任务 6A 的结果使用。
```

原始启动命令：

```bash
cd /data/OpenTau
opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --policy.path=/data/TensorAuto_pi05_base \
  --config_path configs/ph2d/train_pick_cube_h2r_50_50_pi05.json
```

预期 checkpoint：

```text
5000
10000
15000
20000
```

完成标准：

```text
至少训练到 checkpoint 5000，并且没有 data loading error 或 loss NaN。
```

预期训练输出：

```text
outputs/train/YYYY-MM-DD/HH-MM-SS_pi05_ph2d_pick_cube_h2r_50_50/
  train_config.json
  checkpoints/005000/
  checkpoints/010000/
  checkpoints/015000/
  checkpoints/020000/
```

预期训练现象：

```text
1. human dataset 和 robot dataset 都能被 dataset mixture 正常采样。
2. 配置权重是 [0.5, 0.5]，表示训练采样比例是 human:robot = 1:1。
3. loss 可以有波动，但不能变成 nan 或 inf。
4. 这个模型才是 H2R 50/50 实验组。
5. 训练日志本身不能证明 H2R 成功，必须等任务 7 的 held-out embedding evaluation。
```

任务 7 里期望它相对 robot-only 出现的方向：

```text
source linear probe acc 下降
source silhouette 下降
human/robot t-SNE 更混合
trajectory view 里 human/robot 同阶段路径更接近
```

如果出现下面情况，标记为 `[?]` 并先停下来分析：

```text
human 数据集采不到样本
robot 数据集采不到样本
loss = nan / inf
CUDA OOM
checkpoint 5000 没有保存出来
```

## 任务 6B：Human+Robot 50/50 + Global Response CE

- `[x]` 准备一个带全局 `response` 字段的 PH2D 派生数据目录。
- `[x]` 生成 6B 专用训练配置。
- `[x]` 启动 6B 训练，并保存 step 5000 checkpoint。

当前 6B checkpoint：

```text
/data/OpenTau/outputs/train/2026-05-06/07-02-15_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/005000
```

已确认：

```text
training_step = 5000
policy.predict_response = true
dataset root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
response mapping = response
response_drop_prob = 0.0
```

目的：

```text
在不做阶段边界标注的前提下，给 human 和 robot 同一个语言监督目标。
这是低成本的 H2R-style 增强实验，但不是完整阶段级 subtask 监督。
```

建议使用的 canonical response：

```text
pick a cube with the right hand and place it in the plastic bin
```

为什么不用当前原始 task 文本：

```text
当前 pick_cube 的 human 文本是 colorful toy cube，robot 文本是 pink cube。
6B 的重点是让 human/robot 共享同一个语言目标，所以 response 要统一成同一句。
```

建议数据输出：

```text
/data/ph2d/duzetao/ph2d_20dim_v21_global_response
```

这一步不要直接覆盖原始数据：

```text
/data/ph2d/duzetao/ph2d_20dim_v21
```

原因：

```text
原始数据还要继续支持 6A action-only baseline。
6B 是一个派生数据版本，里面每个 parquet 多一个 response 字段。
```

6B 配置应该满足：

```text
dataset root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
policy.predict_response = true
dataset feature mapping 包含 "response": "response"
dataset weights = [0.5, 0.5]
```

预期输出配置：

```text
configs/ph2d/train_pick_cube_h2r_50_50_global_response_pi05.json
```

启动命令：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0,1 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --config_path configs/ph2d/train_pick_cube_h2r_50_50_global_response_pi05.json
```

重要：

```text
不要在 6B 启动命令里加 --policy.path=/data/TensorAuto_pi05_base。
这个参数会让 OpenTau 从 /data/TensorAuto_pi05_base/config.json 重新加载 policy config，
从而覆盖掉训练配置里的 predict_response=true。

如果需要改预训练路径，使用配置文件里的 policy.pretrained_path，
或者 CLI 覆盖 --policy.pretrained_path=/data/TensorAuto_pi05_base。
```

完成标准：

```text
至少训练到 checkpoint 5000。
日志里 MSE 和 CE 都正常出现，没有 nan/inf。
CE 此时包含 FAST action token CE + response language CE。
```

预期结果：

```text
相对 6A，6B 可能更容易降低 source acc，让 human/robot embedding 靠近。
但因为 response 每帧都相同，它只能提供任务级对齐，不提供阶段级时序对齐。
所以 6B 不一定会产生清晰的一条一条 trajectory manifold。
```

如果 6B 没明显改善：

```text
不要急着否定 H2R 思路。
这更可能说明任务级 response 太粗，需要任务 6C 的阶段级 response。
```

## 任务 6B-canonical-prompt：Human+Robot 50/50 + Same Prompt/Response

- `[x]` 生成训练配置。
- `[ ]` 启动 5000 step 训练。
- `[ ]` 训练完成后，按 `first200/images/lang/all_prefix` 重跑 embedding 可视化和 diagnostics。

目的：

```text
检查训练时 human/robot 的输入 prompt 不同，是否会阻碍 embedding 融合。
这个实验不是阶段级 6C，只是 6B 的低成本语言输入消融。
```

配置：

```text
configs/ph2d/train_pick_cube_h2r_50_50_canonical_prompt_response_pi05.json
```

关键差异：

```text
dataset root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
prompt mapping = response
response mapping = response
policy.predict_response = true
steps = 5000
save_freq = 5000
```

也就是说，训练 batch 里：

```text
batch["prompt"]   = pick a cube with the right hand and place it in the plastic bin
batch["response"] = pick a cube with the right hand and place it in the plastic bin
```

启动命令：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=4,5,6,7 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config_4gpu.yaml \
  --config_path configs/ph2d/train_pick_cube_h2r_50_50_canonical_prompt_response_pi05.json
```

如果只用两张卡：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=4,5 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --config_path configs/ph2d/train_pick_cube_h2r_50_50_canonical_prompt_response_pi05.json
```

重要：

```text
不要加 --policy.path=/data/TensorAuto_pi05_base。
预训练底座已经写在配置里的 policy.pretrained_path。
```

预期判断：

```text
如果 source silhouette 比 6B step 5000 更低，说明统一训练 prompt 有帮助。
如果 source acc 仍然是 1.0，说明 human/robot 仍线性可分，视觉域或 action 语义仍是主因。
如果基本没有变化，说明原始 prompt 差异不是当前瓶颈。
```

## 任务 6C：Human+Robot 50/50 + Phase Response CE

- `[?]` 先待定，等 PH2D 有阶段级 `response` 字段之后再启动。

目的：

```text
更接近 H2R 论文里的训练方式：
  低层动作监督 = flow matching MSE + FAST action token CE
  高层语义监督 = response/subtask language CE
```

为什么现在不能直接做：

```text
当前 PH2D parquet 里没有每帧或每段的 coarse stage / subtask 标签。
任务 6B 只补了全局任务级 response，不包含阶段边界。
任务 6C 需要更细的阶段级 response。
```

需要先准备的数据：

```text
每一帧或每一段都要有一个 response 字段，例如：
  approach the cube
  grasp the cube
  lift the cube
  move the cube to the bin
  release the cube
```

最重要的规则：

```text
human 和 robot 在同一个行为阶段必须使用同一个 canonical response 文本。
否则模型学到的是两套语言标签，不利于 human/robot embedding 对齐。
```

可选标注方式：

```text
1. 手动标少量 episode 的阶段边界，质量最高，但最慢。
2. 用时间比例粗分 episode，例如 0-20%、20-45%、45-70%、70-90%、90-100%，最快但噪声大。
3. 用动作/state/gripper/高度等规则自动切阶段，折中，但需要先检查 PH2D 字段含义。
```

完成标准：

```text
1. PH2D 的标准映射里包含 "response": "response"。
2. 训练配置里 predict_response=true。
3. 抽样检查 human/robot 的 response 文本合理，并且同阶段文本一致。
4. 能训练到 checkpoint 5000，没有 data loading error 或 loss NaN。
```

预期结果：

```text
相对 6B，6C 更应该提高 human/robot 同阶段 embedding overlap。
如果 6B 只有轻微混合，但 6C 的 trajectory 更接近，说明阶段级语言监督确实在帮助对齐。
```

### 2026-05-07：6B-canonical-prompt step 2000 probe

checkpoint:

```text
outputs/train/2026-05-07/06-16-23_pi05_ph2d_pick_cube_h2r_50_50_canonical_prompt_response/checkpoints/002000
```

评估设置：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
split_name = test_shared
filter_coarse_task = pick_cube
balance_by = source
num_samples = 400
override_prompt = pick a cube with the right hand and place it in the plastic bin
include_response = true
```

结果：

```text
pool        source silhouette   source acc
first200    0.2590              1.0000
images      0.2682              1.0000
lang        0.2554              1.0000
all_prefix  0.2756              1.0000
```

和 6B global response step 5000 对比：

```text
pool        6B step5000 sil   6B-canonical-prompt step2000 sil
first200    0.1481            0.2590
images      0.1161            0.2682
lang        0.1275            0.2554
all_prefix  0.1217            0.2756
```

当前判断：

```text
step 2000 时，统一训练 prompt 并没有让 human/robot embedding 更混合。
source acc 仍然是 1.0，说明 human/robot 仍线性可分。
silhouette 比 6B step 5000 更高，可能是训练步数还短，也可能说明 prompt 差异不是主要瓶颈。
下一步如果要公平比较，应看同实验 step 5000；如果 step 5000 仍无改善，则优先转向阶段级 response 和 action 语义修正。
```

### 2026-05-07：6B-canonical-prompt step 5000 probe

checkpoint:

```text
outputs/train/2026-05-07/06-16-23_pi05_ph2d_pick_cube_h2r_50_50_canonical_prompt_response/checkpoints/005000
```

评估设置：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
split_name = test_shared
filter_coarse_task = pick_cube
balance_by = source
num_samples = 400
override_prompt = pick a cube with the right hand and place it in the plastic bin
include_response = true
```

结果：

```text
pool        source silhouette   source acc
first200    0.1873              1.0000
images      0.1970              1.0000
lang        0.2263              1.0000
all_prefix  0.2068              1.0000
```

和同实验 step 2000 对比：

```text
pool        step2000 sil   step5000 sil
first200    0.2590         0.1873
images      0.2682         0.1970
lang        0.2554         0.2263
all_prefix  0.2756         0.2068
```

和 6B global response step 5000 对比：

```text
pool        6B global step5000 sil   6B-canonical-prompt step5000 sil
first200    0.1481                   0.1873
images      0.1161                   0.1970
lang        0.1275                   0.2263
all_prefix  0.1217                   0.2068
```

当前判断：

```text
从 step 2000 到 step 5000，canonical-prompt 版本确实让 source silhouette 下降。
但与 6B global response step 5000 相比，它仍然更分开，且 source acc 仍为 1.0。
所以“训练时把 input prompt 也统一”不是当前主要瓶颈。
后续优先级应转向 6D/6E all shared-task diversity experiments。
```

## 任务 6D/6E：PH2D All Shared-Task Diversity Experiments

目的：

```text
验证当前 pick_cube-only 实验是否因为任务多样性太低，导致 human/robot embedding 一直按 source 分开。
这一步更接近 H2R 论文里的 increased pretraining diversity 思路。
```

任务统计：

```text
统计文件:
  claude/ph2d/ph2d_all_shared_task_summary.csv
  claude/ph2d/ph2d_all_shared_task_plan.json

推荐 v1 shared tasks:
  pick_cube
  pick_dynamixel_box
  pick_soda_can_or_bottle
  pour_chocolate

排除:
  pick_box

原因:
  pick_box 虽然 human/robot 都有，但 robot 只有 4 个 episode，不适合第一版 50/50 训练。
```

生成的 response 派生数据：

```text
/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response
```

构建脚本：

```text
claude/ph2d/build_all_global_response_dataset.py
```

构建方式：

```text
parquet 被重写并加入 response 列。
meta/info.json 加入 response string feature。
videos 使用 hard link 复用原始 v21 视频，不重新编码。
```

数据规模：

```text
原始总 episode = 1798
原始总 frames = 416536
非空 response episode = 1010
非空 response frames = 279306
train_shared_human = 407 episodes
train_shared_robot = 400 episodes
test_shared_human = 103 episodes
test_shared_robot = 100 episodes
```

canonical response：

```text
pick_cube:
  pick a cube with the right hand and place it in the plastic bin

pick_dynamixel_box:
  pick a dynamixel box with the right hand and place it in the plastic bin

pick_soda_can_or_bottle:
  pick a soda can or bottle with the right hand and place it in the plastic bin

pour_chocolate:
  pour chocolate from the bottle into the cup
```

训练配置：

```text
6D action-only:
  configs/ph2d/train_ph2d_shared_h2r_50_50_pi05.json

6E global response:
  configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_pi05.json

6E canonical prompt + response:
  configs/ph2d/train_ph2d_shared_h2r_50_50_canonical_prompt_response_pi05.json

6F canonical prompt + response, no FAST CE:
  configs/ph2d/train_ph2d_shared_h2r_50_50_canonical_prompt_response_no_fast_ce_pi05.json
```

当前配置均为探索版：

```text
steps = 5000
save_freq = 5000
human/robot weights = [0.5, 0.5]
val_freq = 0
```

建议训练顺序：

```text
1. 先跑 6E global response 5000 step。
2. 如果 loss 正常，再跑 6D action-only 5000 step 作为对照。
3. 如果 6E 比 6D 明显更融合，再考虑 20000 step。
4. canonical-prompt-response 是可选消融，优先级低于 6E。
5. 如果 6E source acc/silhouette 仍高，跑 6F 检查 FAST action CE 是否在拉开 human/robot VLM embedding。
```

6E 启动命令：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=4,5,6,7 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config_4gpu.yaml \
  --config_path configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_pi05.json
```

6D 启动命令：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=4,5,6,7 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config_4gpu.yaml \
  --config_path configs/ph2d/train_ph2d_shared_h2r_50_50_pi05.json
```

重要：

```text
不要加 --policy.path=/data/TensorAuto_pi05_base。
预训练底座已经写在配置里的 policy.pretrained_path。
```

6F no FAST CE 启动命令：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=4,5 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --config_path configs/ph2d/train_ph2d_shared_h2r_50_50_canonical_prompt_response_no_fast_ce_pi05.json
```

6F 只改变一个变量：

```text
policy.fast_action_ce_weight = 0.0

保留:
  response CE
  flow matching MSE
  canonical prompt = response
  human/robot 50/50 sampling
```

训练后评估：

```text
同一 checkpoint 同时评估:
  all shared-task held-out
  pick_cube held-out

重点看:
  source silhouette 是否下降
  source acc 是否低于 1.0
  task/coarse_task 结构是否仍然保留
  cross-source same-task NN 是否上升
```

### 2026-05-07：6E-canonical-prompt all shared-task step 5000 probe

checkpoint:

```text
outputs/train/2026-05-07/11-03-09_pi05_ph2d_shared_h2r_50_50_canonical_prompt_response/checkpoints/005000
```

checkpoint 目录说明：

```text
同一次 6 卡保存出现了两个相邻目录：
  11-03-09/.../checkpoints/005000
  11-03-08/.../checkpoints/005000

11-03-09 目录包含 train_config.json、training_step.json、mp_rank_00_model_states.pt 和 rank0-4 optimizer shards。
11-03-08 目录只包含 rank5 optimizer shard。
因此可视化使用 11-03-09；如果要 resume，两个目录都先不要删。
```

评估设置：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response
split_name = test_shared
balance_by = coarse_task_source
num_samples = 400
prompt_from_response = true
include_response = true
```

采样分布：

```text
source counts = human 200 / robot 200
coarse task counts:
  pick_cube = 100
  pick_dynamixel_box = 100
  pick_soda_can_or_bottle = 100
  pour_chocolate = 100
response unique nonempty = 4
```

结果：

```text
pool        source silhouette   source acc       coarse task silhouette
first200    0.0912              0.9975 +/- .0050 0.0172
images      0.0929              0.9975 +/- .0050 0.0187
lang        0.0900              0.9950 +/- .0061 0.0189
all_prefix  0.0946              0.9950 +/- .0061 0.0186
```

输出目录：

```text
outputs/ph2d_shared_h2r_v21/h2r_all_shared_005000_canonical_prompt_response_first200
outputs/ph2d_shared_h2r_v21/h2r_all_shared_005000_canonical_prompt_response_images
outputs/ph2d_shared_h2r_v21/h2r_all_shared_005000_canonical_prompt_response_lang
outputs/ph2d_shared_h2r_v21/h2r_all_shared_005000_canonical_prompt_response_all_prefix
```

当前判断：

```text
相对 pick_cube-only 6B/6B-canonical-prompt，all shared-task 的 source silhouette 明显更低。
这支持“增加 PH2D 任务多样性确实让 human/robot 表征靠近”的方向。
但 source acc 仍接近 1.0，说明 human/robot 仍基本线性可分，还没有真正融合。
coarse task silhouette 很低，说明当前 embedding 也没有非常清晰地按 coarse task 分块。
等 20000 step checkpoint 后，需要同样评估，并补充 cross-source same-task NN。
```

### 2026-05-08：6E-canonical-prompt all shared-task step 15000 probe

checkpoint:

```text
outputs/train/2026-05-07/11-03-09_pi05_ph2d_shared_h2r_50_50_canonical_prompt_response/checkpoints/015000
```

checkpoint 目录说明：

```text
11-03-09 目录是主目录，包含 train_config.json 和 mp_rank_00_model_states.pt。
11-03-08 目录只包含 rank5 optimizer shard。
已将 rank5 optimizer shard 和 random_states_5.pkl 复制回 11-03-09 的 015000 主目录，方便后续 resume。
```

评估设置：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response
split_name = test_shared
balance_by = coarse_task_source
num_samples = 400
prompt_from_response = true
include_response = true
```

结果：

```text
pool        source silhouette   source acc       coarse task silhouette
first200    0.0882              0.9875 +/- .0079 0.0047
images      0.0916              0.9900 +/- .0050 0.0066
lang        0.0754              0.9775 +/- .0094 0.0060
all_prefix  0.0916              0.9875 +/- .0000 0.0067
```

输出目录：

```text
outputs/ph2d_shared_h2r_v21/h2r_all_shared_015000_canonical_prompt_response_first200
outputs/ph2d_shared_h2r_v21/h2r_all_shared_015000_canonical_prompt_response_images
outputs/ph2d_shared_h2r_v21/h2r_all_shared_015000_canonical_prompt_response_lang
outputs/ph2d_shared_h2r_v21/h2r_all_shared_015000_canonical_prompt_response_all_prefix
```

当前判断：

```text
相对 step 5000，step 15000 的 source acc 有小幅下降，尤其 lang pool 从 0.9950 降到 0.9775。
source silhouette 也略降，说明继续训练确实有一点点把 human/robot 拉近。
但 source acc 仍然很高，human/robot 还没有真正混到不可线性分。
下一步继续看 20000 step，以及对比 6F no-FAST-CE。
```

## 任务 7：Held-Out Embedding Evaluation

这个评估要分别比较 `base`、`robot-only`、`6A`、`6B`，以及以后如果补了阶段标签的 `6C`。

- `[ ]` 在 held-out `pick_cube` test episode 上，对 base、robot-only checkpoint、H2R checkpoint 提取 embedding。
- `[x]` 对 6B step 5000 补充 canonical prompt + response-conditioned probe。

所有 checkpoint 必须用同一套测试条件：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21
manifest = claude/ph2d_v21/ph2d_manifest.csv
split_file = claude/ph2d_v21/ph2d_splits_h2r.json
split_name = test_shared
filter_coarse_task = pick_cube
balance_by = source
pool_mode = first200
```

主要指标：

```text
source linear probe acc
source silhouette
cross-source nearest-neighbor same-stage / same-time-bin rate
trajectory visualization by episode
```

期望看到的 H2R 趋势：

```text
source acc: base >= robot-only > H2R 50/50
human/robot t-SNE: H2R 应该比 base 更混合
trajectory view: H2R 里 human/robot 路径应该更接近
```

### 2026-05-06：6B canonical response probe

checkpoint:

```text
outputs/train/2026-05-06/07-02-15_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/005000
```

probe 条件：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
override_prompt = pick a cube with the right hand and place it in the plastic bin
include_response = true
response = pick a cube with the right hand and place it in the plastic bin
num_samples = 400
source balance = human 200 / robot 200
```

结果：

```text
pool        source silhouette   source acc
first200    0.1481              1.0000
images      0.1161              1.0000
lang        0.1275              1.0000
all_prefix  0.1217              1.0000
```

输出目录：

```text
outputs/ph2d_pick_cube_v21/h2r_global_response_005000_canonical_response_first200
outputs/ph2d_pick_cube_v21/h2r_global_response_005000_canonical_response_images
outputs/ph2d_pick_cube_v21/h2r_global_response_005000_canonical_response_lang
outputs/ph2d_pick_cube_v21/h2r_global_response_005000_canonical_response_all_prefix
```

当前判断：

```text
canonical prompt 和 response-conditioned prefix 会让 source silhouette 进一步下降，
说明 human/robot 在 embedding 空间里更近了一点。
但 source linear probe acc 仍然是 1.0，说明 6B step 5000 还没有真正把 human/robot 混到不可分。
下一步优先考虑 6C 阶段级 response，或者继续比较 6B 更长 step 的 checkpoint。
```

### 2026-05-06：6B step 10000 canonical response probe

checkpoint:

```text
outputs/train/2026-05-06/07-02-15_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/010000
```

probe 条件与 step 5000 完全一致：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
override_prompt = pick a cube with the right hand and place it in the plastic bin
include_response = true
response = pick a cube with the right hand and place it in the plastic bin
num_samples = 400
source balance = human 200 / robot 200
```

结果：

```text
pool        step 5000 silhouette   step 10000 silhouette   step 10000 source acc
first200    0.1481                 0.1163                  1.0000
images      0.1161                 0.0978                  1.0000
lang        0.1275                 0.1077                  1.0000
all_prefix  0.1217                 0.1035                  1.0000
```

输出目录：

```text
outputs/ph2d_pick_cube_v21/h2r_global_response_010000_canonical_response_first200
outputs/ph2d_pick_cube_v21/h2r_global_response_010000_canonical_response_images
outputs/ph2d_pick_cube_v21/h2r_global_response_010000_canonical_response_lang
outputs/ph2d_pick_cube_v21/h2r_global_response_010000_canonical_response_all_prefix
```

当前判断：

```text
step 10000 相比 step 5000 的 source silhouette 全部下降，
说明继续训练确实让 human/robot representation 更接近。
但 source linear probe acc 仍是 1.0，说明还没有达到真正混合。
下一步可以继续检查 step 20000，或者开始做 6C 阶段级 response。
```

### 2026-05-07：6B step 20000 canonical response probe

checkpoint:

```text
outputs/train/2026-05-06/07-02-15_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/020000
```

probe 条件与 step 5000/10000 完全一致：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_global_response
override_prompt = pick a cube with the right hand and place it in the plastic bin
include_response = true
response = pick a cube with the right hand and place it in the plastic bin
num_samples = 400
source balance = human 200 / robot 200
```

结果：

```text
pool        step 5000 silhouette   step 10000 silhouette   step 20000 silhouette   step 20000 source acc
first200    0.1481                 0.1163                  0.1066                  1.0000
images      0.1161                 0.0978                  0.0866                  1.0000
lang        0.1275                 0.1077                  0.0989                  1.0000
all_prefix  0.1217                 0.1035                  0.0926                  1.0000
```

输出目录：

```text
outputs/ph2d_pick_cube_v21/h2r_global_response_020000_canonical_response_first200
outputs/ph2d_pick_cube_v21/h2r_global_response_020000_canonical_response_images
outputs/ph2d_pick_cube_v21/h2r_global_response_020000_canonical_response_lang
outputs/ph2d_pick_cube_v21/h2r_global_response_020000_canonical_response_all_prefix
```

当前判断：

```text
step 20000 相比 step 10000 继续降低 source silhouette，
说明 6B 的训练确实在持续把 human/robot representation 拉近。
但 source linear probe acc 仍是 1.0，肉眼 t-SNE 也仍能分开，
所以 global response 6B 还没有实现真正的 human/robot embedding 混合。
下一步更应该做 6C 阶段级 response，而不是只继续拉长 6B。
```

### 2026-05-07：prompt 是否导致 lang embedding 分离

目的：

```text
快速检查 human/robot 原始 prompt 不同，是否是 lang token embedding 分离的主要原因。
```

checkpoint:

```text
outputs/train/2026-05-06/07-02-15_pi05_ph2d_pick_cube_h2r_50_50_global_response/checkpoints/020000
```

结果：

```text
case                            source silhouette   source acc
original_prompt_no_response      0.0994              1.0000
canonical_prompt_no_response     0.0989              1.0000
canonical_prompt_with_response   0.0989              1.0000
```

输出目录：

```text
outputs/ph2d_pick_cube_v21/h2r_global_response_020000_original_prompt_lang
outputs/ph2d_pick_cube_v21/h2r_global_response_020000_canonical_prompt_lang
outputs/ph2d_pick_cube_v21/h2r_global_response_020000_canonical_response_lang
```

当前判断：

```text
统一 prompt 对 lang embedding 的 source silhouette 几乎没有影响。
所以目前 lang embedding 的 human/robot 可分性主要不是 prompt 文本差异造成的。
即使用同一句 prompt，lang token final hidden states 仍会通过 attention 接收图像/观测上下文，
因此仍然可能保留 source/domain 信息。
```

## 任务 8：Trajectory Visualization

- `[?]` 添加或运行 trajectory-style visualization。

目的：

```text
每条线代表一个 episode，按 frame 时间顺序把点连起来。
```

这个先待定，等至少有一个 robot-only 或 H2R checkpoint 之后再做。

## 任务 9：是否扩展到更多任务

- `[?]` 决定是否从 `pick_cube` 扩展到其他任务。

判断规则：

```text
如果 H2R 50/50 能降低 source acc，并改善 trajectory overlap，就扩展到 pick_dynamixel_box 或全部 shared tasks。
如果 H2R 没有改善 alignment，就先检查数据、动作、语言映射，不要急着扩大训练。
```

## 下次回来先看这些文件

```text
claude/ph2d/pick_cube_h2r_quest_log.md
configs/ph2d/train_pick_cube_config_summary.json
outputs/ph2d_pick_cube_v21/base_first200/embedding_diagnostics.txt
```

## 任务 10：H2R Alignment Ablation Series

- `[x]` 建立从最容易融合到完整 6E 的 E0-E4 控制变量系列。

核心原因：

```text
当前 canonical prompt/response 仍然可能被真实图像、discrete state 文本、
discrete action token 和 FAST CE 监督分开。
因此需要从 constant image + zero state + response-only 开始，
再逐步加回 real image、real state、FAST CE 和 MSE。
```

说明文档：

```text
claude/ph2d/h2r_alignment_experiment_series.md
```

配置生成脚本：

```text
claude/ph2d/write_h2r_alignment_ablation_configs.py
```

生成的训练配置：

```text
configs/ph2d/train_ph2d_align_E0_constant_image_zero_state_response_only_pi05.json
configs/ph2d/train_ph2d_align_E1_real_image_zero_state_response_only_pi05.json
configs/ph2d/train_ph2d_align_E2_real_image_real_state_response_only_pi05.json
configs/ph2d/train_ph2d_align_E3_real_image_real_state_response_fast_ce_pi05.json
configs/ph2d/train_ph2d_align_E4_full_6E_pi05.json
```

解释规则：

```text
E0 不混：优先查实现或可视化。
E0 混、E1 分：视觉域差异是主因。
E1 混、E2 分：state 泄露是主因。
E2 混、E3 分：FAST action token/CE 是主因。
E3 接近 E4：flow MSE 不是 VLM embedding 分离主因。
```

### E0b：original prompt + canonical response 变体

- `[x]` 添加 E0b 配置，用来检查原始 prompt 文本差异本身是否携带 source 信息。

配置：

```text
configs/ph2d/train_ph2d_align_E0b_original_prompt_zero_state_response_only_pi05.json
```

和 E0 相同：

```text
constant_image_inputs = true
zero_state_inputs = true
include_discrete_actions_in_prefix = false
fast_action_ce_weight = 0.0
loss_weighting = {"MSE": 0, "CE": 1}
response = canonical response
```

和 E0 不同：

```text
E0:  prompt = response
E0b: prompt = task
```

判断规则：

```text
如果 E0b source acc 明显高于 E0，说明原始 prompt 写法本身带 human/robot source 信息。
如果 E0b source acc 仍接近随机，说明 prompt 文本差异不是主要 source 分离原因。
```

### 2026-05-08：E0b original prompt step 400 probe

checkpoint:

```text
outputs/train/2026-05-08/16-16-01_pi05_ph2d_align_E0b_original_prompt_zero_state_response_only/checkpoints/000400
```

probe 条件：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response
split = test_shared
num_samples = 400
source balance = human 200 / robot 200
prompt = original task
response = canonical response
include_response = true
constant_image_inputs = true
zero_state_inputs = true
include_discrete_actions_in_prefix = false
```

结果：

```text
pool        source silhouette PCA50   source acc          coarse task silhouette PCA50
first200    0.0604                    0.9650 +/- 0.0330  0.7392
images      0.0581                    0.9650 +/- 0.0330  0.7386
lang        0.0487                    0.9700 +/- 0.0232  0.7963
all_prefix  0.0543                    0.9650 +/- 0.0330  0.7535
```

输出目录：

```text
outputs/ph2d_shared_h2r_v21/h2r_align_E0b_000400_original_prompt_zero_state_response_only_first200
outputs/ph2d_shared_h2r_v21/h2r_align_E0b_000400_original_prompt_zero_state_response_only_images
outputs/ph2d_shared_h2r_v21/h2r_align_E0b_000400_original_prompt_zero_state_response_only_lang
outputs/ph2d_shared_h2r_v21/h2r_align_E0b_000400_original_prompt_zero_state_response_only_all_prefix
```

当前判断：

```text
E0 source acc 约 0.42，E0b source acc 约 0.96-0.97。
只把 prompt 从 canonical response 换回 original task，就恢复出很强 source 可分性。
所以 PH2D 原始 task/prompt 文本本身携带明显 human/robot source 信息。
后续 H2R alignment 实验不能直接混用原始 prompt 作为输入 prompt；
至少要用 canonical prompt，或者做 prompt normalization。
```

### 2026-05-08：base checkpoint original prompt probe

checkpoint:

```text
/data/TensorAuto_pi05_base
```

probe 条件：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response
split = test_shared
num_samples = 400
source balance = human 200 / robot 200
prompt = original task
response = canonical response
include_response = true
force_predict_response = true
constant_image_inputs = true
zero_state_inputs = true
```

结果：

```text
pool        source silhouette PCA50   source acc          coarse task silhouette PCA50
lang        0.0705                    0.9700 +/- 0.0232  0.6565
all_prefix  0.0799                    0.9700 +/- 0.0232  0.6371
```

输出目录：

```text
outputs/ph2d_shared_h2r_v21/h2r_base_original_prompt_constant_image_zero_state_response_lang
outputs/ph2d_shared_h2r_v21/h2r_base_original_prompt_constant_image_zero_state_response_all_prefix
```

当前判断：

```text
base checkpoint 也没有把 human/robot 原始 prompt 的语义差异混起来。
在没有真实图像、没有 state、没有 action token 的条件下，仅原始 prompt 文本就能让 source acc 达到 0.97。
这说明 source 可分性来自 prompt 文本本身的分布差异，而不是 PH2D 微调后才产生的。
```

### 2026-05-08：all-task 6E canonical prompt/response step 20000 probe

checkpoint:

```text
outputs/train/2026-05-07/11-03-09_pi05_ph2d_shared_h2r_50_50_canonical_prompt_response/checkpoints/020000
```

probe 条件：

```text
dataset_root = /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response
split = test_shared
num_samples = 400
source balance = human 200 / robot 200
coarse tasks = pick_soda_can_or_bottle, pick_dynamixel_box, pick_cube, pour_chocolate
prompt_from_response = true
include_response = true
```

结果：

```text
pool        source silhouette PCA50   source acc          coarse task silhouette PCA50
first200    0.0932                    0.9825 +/- 0.0061  0.0019
images      0.0974                    0.9875 +/- 0.0079  0.0040
lang        0.0722                    0.9875 +/- 0.0079  0.0048
all_prefix  0.0964                    0.9875 +/- 0.0079  0.0040
```

输出目录：

```text
outputs/ph2d_shared_h2r_v21/h2r_all_shared_020000_canonical_prompt_response_first200
outputs/ph2d_shared_h2r_v21/h2r_all_shared_020000_canonical_prompt_response_images
outputs/ph2d_shared_h2r_v21/h2r_all_shared_020000_canonical_prompt_response_lang
outputs/ph2d_shared_h2r_v21/h2r_all_shared_020000_canonical_prompt_response_all_prefix
```

当前判断：

```text
step 20000 没有出现明显 human/robot 混合。
相对 step 15000，lang 的 source silhouette 从 0.0754 降到 0.0722，
但 source linear probe acc 仍接近 0.98-0.99，说明高维空间中 source 仍然很容易分。
这支持继续做 E0-E4 ablation，而不是只延长 6E 训练。
```

### 2026-05-08：PH2D weak subtask_response dataset

生成了一个带粗粒度逐帧 subtask 标注的派生数据集：

```text
/data/ph2d/duzetao/ph2d_20dim_v21_all_subtask_response
```

生成脚本：

```text
/data/OpenTau/claude/ph2d/build_ph2d_subtask_response_dataset.py
```

来源数据：

```text
/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response
```

新增字段：

```text
subtask_response
```

标注范围：

```text
pick_cube
pick_dynamixel_box
pick_soda_can_or_bottle
pour_chocolate
```

统计：

```text
selected episodes = 1010
selected frames   = 279306
```

标注策略：

```text
不是统一写 object。
脚本会从每条 episode 的 clean_task 中抽取具体 object / target / cup / liquid 文本。
例如：
- colorful toy cube
- pink cube
- black dynamixel box
- red mtn bottle
- blue coke bottle
- black chocolate bottle
- red party cup
```

样例：

```text
pick a colorful toy cube ...
  -> approach the colorful toy cube
  -> grasp the colorful toy cube
  -> lift the colorful toy cube
  -> move the colorful toy cube to the plastic bin
  -> place the colorful toy cube in the plastic bin
  -> release the colorful toy cube

pour with black chocolate bottle + red party cup
  -> approach the black chocolate bottle and red party cup
  -> grasp the black chocolate bottle and red party cup
  -> lift the black chocolate bottle
  -> move the black chocolate bottle above the red party cup
  -> pour the black chocolate into the red party cup
  -> place the red party cup and black chocolate bottle down
```

对应训练配置：

```text
/data/OpenTau/configs/ph2d/train_ph2d_shared_h2r_50_50_original_prompt_subtask_response_pi05.json
```

这个配置使用原始 prompt 和 subtask CE：

```json
"prompt": "task",
"response": "subtask_response"
```

同时也生成了一个 canonical prompt 对照：

```text
/data/OpenTau/configs/ph2d/train_ph2d_shared_h2r_50_50_canonical_prompt_subtask_response_pi05.json
```
