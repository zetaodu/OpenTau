# RoboCasa GR1 / PH2D H2R / OpenTau PI05 工程笔记

这份笔记记录两条线：

1. 已经跑通的 PH2D human + robot action 处理、`ee_delta` stats、PI05 训练、embedding 可视化流程。
2. 从安装/配置 RoboCasa 到 headless offscreen demo 跑通的环境问题和解决方式。

后续开始 GR1 smoke、GR1 数据采集、GR1-only PI05 训练时，继续在这里追加。

---

## 1. PH2D Human + Robot Action 处理总结

### 1.1 目标

目标是把 PH2D 的 human/robot 数据处理成一个可以直接用于 OpenTau PI05 cotrain 的数据集：

- human 和 robot 都使用 20 维双手 EEF action/state 表示。
- human episode 的时间轴对齐到 robot episode 的时间长度。
- human 和 robot 使用相同或语义相近的 `response` 监督。
- PI05 使用 `ee_delta` 作为 action target。
- 严格采样时，训练 sample 起点只从真实图像帧开始，避免从 human 对齐后重复图像帧开始。

最终当前主数据 root 是：

```text
/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats
```

当前训练 config 是：

```text
configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json
```

---

### 1.2 起点数据

原始/基础 PH2D 数据：

```text
/data/ph2d/duzetao/ph2d_20dim_pa_v21
```

manifest：

```text
/data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv
```

当前处理的 coarse tasks：

```text
pick_cube
pick_dynamixel_box
pick_soda_can_or_bottle
pour_chocolate
```

20D EEF schema：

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

PI05 `ee_delta` pose slices：

```text
0:9,10:19
```

也就是只对左右手 `xyz + rot6d` 做 EEF delta，两个 gripper 维度保持 absolute value。

---

### 1.3 Human-to-Robot 时间对齐

处理脚本：

```text
claude/ph2d/build_human_to_robot_aligned_v21.py
```

核心算法：

- robot episode 保持 passthrough，不改长度、不改图像、不改 action。
- human episode 用 MVM-DTW 对齐到同任务 robot template 的时间长度。
- `--method mvm10` 是当前使用的方法。
- `--template-mode nearest_length` 选择长度接近的 robot episode 作为 template。
- human action/state 在新时间轴上重采样。
- rot6d 不直接线性插值，而是按 `rot6d -> SO(3) matrix -> Slerp -> rot6d` 处理。
- human 图像使用 nearest source frame 重新编码。
- 输出每一行的 alignment metadata。

关键 metadata：

```text
alignment.source_frame_float
alignment.source_frame_nearest
alignment.has_real_image_start
alignment.target_length
alignment.target_robot_episode
alignment.method
```

`alignment.has_real_image_start` 的含义：

- `True`：这一行对应一个新的真实 source image frame，可以作为训练 sample 起点。
- `False`：这一行是为了拉长 human 时间轴产生的重复/插值位置，不应该作为 sample 起点。

生成 aligned 数据命令：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python claude/ph2d/build_human_to_robot_aligned_v21.py \
  --src-root /data/ph2d/duzetao/ph2d_20dim_pa_v21 \
  --dst-root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10 \
  --manifest /data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv \
  --coarse-tasks pick_cube pick_dynamixel_box pick_soda_can_or_bottle pour_chocolate \
  --method mvm10 \
  --template-mode nearest_length \
  --overwrite \
  --video-codec libx264 \
  --crf 28
```

这次生成结果摘要：

```text
human_episodes: 510
human_source_frames: 80886
human_aligned_frames: 144173
robot_episodes: 500
robot_source_frames: 198420
robot_aligned_frames: 198420
```

注意：

- 处理进度在 389 左右突然变快，是因为后半段主要是 robot passthrough 或视频处理成本更低，不代表跳过失败。

---

### 1.4 Global Response 处理

处理脚本：

```text
claude/ph2d/build_all_global_response_dataset.py
```

目标：

- 给 human/robot 同任务数据写入统一的 `response`。
- 让 PI05 同时学 action flow matching 和 response CE。
- 避免 human/robot 因为 response 文本不一致被额外拉开。

命令：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python claude/ph2d/build_all_global_response_dataset.py \
  --src_root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10 \
  --dst_root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --manifest /data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv \
  --coarse_tasks pick_cube pick_dynamixel_box pick_soda_can_or_bottle pour_chocolate \
  --overwrite
```

中间数据 root：

```text
/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response
```

---

### 1.5 ee_delta Action Stats

处理脚本：

```text
src/opentau/scripts/prepare_delta_action_stats.py
```

这个脚本不重写 parquet 里的 raw action，而是生成一个新的 dataset root，并把 `meta/episodes_stats.jsonl` 和 `meta/stats.json` 改成 PI05 `ee_delta` 训练真正会看到的 action target stats。

严格采样版必须传：

```text
--sample-start-mask-key alignment.has_real_image_start
```

原因：

- strict sampler 训练时只从 `alignment.has_real_image_start=True` 的行开始 sample。
- 如果 stats 计算时把所有插值/重复行都当作起点，stats 和训练 target 分布不匹配。
- 之前 normalized action target 爆炸，就是因为 stats root 和训练 target 语义不一致。

生成 ee_delta stats root 命令：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python src/opentau/scripts/prepare_delta_action_stats.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --copy-to /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats \
  --delta-mode ee_delta \
  --pose-slices "0:9,10:19" \
  --sample-start-mask-key alignment.has_real_image_start \
  --chunk-size 50 \
  --overwrite
```

最终用于训练的数据 root：

```text
/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats
```

---

### 1.6 Strict Sampler 相关代码改动

记录文档：

```text
docs/ph2d_h2r_strict_sampler_changes.md
```

核心代码改动：

```text
src/opentau/configs/default.py
src/opentau/datasets/factory.py
src/opentau/datasets/lerobot_dataset.py
src/opentau/datasets/compute_stats.py
src/opentau/scripts/prepare_delta_action_stats.py
```

新增能力：

```json
"sample_start_mask_key": "alignment.has_real_image_start"
```

语义：

- 只限制训练 sample 的起始 row。
- 不截断 episode。
- action chunk 和 observation history 仍然可以访问完整 episode。

验证测试：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python -m pytest \
  tests/datasets/test_lerobot_sample_start_mask.py \
  tests/datasets/test_compute_stats_shape_validation.py \
  tests/scripts/test_prepare_delta_action_stats.py \
  tests/scripts/test_build_human_to_robot_aligned_v21.py \
  -q
```

---

## 2. 诊断和修复记录

### 2.1 Delta Stats 离线诊断

脚本：

```text
claude/ph2d/diagnose_delta_action_normalization.py
```

用途：

- 不加载 PI05。
- 直接读 config 和 dataset。
- 用和 strict sampler 相同的起点 mask 重新计算 delta/ee_delta chunks。
- 再用 dataset stats normalize，检查 normalized target 是否已经过大。

命令：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python claude/ph2d/diagnose_delta_action_normalization.py \
  --config configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json \
  --max-episodes-per-dataset 24 \
  --max-starts-per-episode 64
```

修复后的关键结果：

```text
combined sampled targets normalized by mixture stats
normalized mean(z^2): 0.9682
|z| quantiles: p50=0.269 p90=1.366 p99=3.777 p999=7.186 max=26.200
```

解释：

- mean(z^2) 接近 1，说明 stats 和真实训练 target 分布基本匹配。
- 少量 max 比较大是长尾，不是整体爆炸。

---

### 2.2 Dataloader 诊断

脚本：

```text
claude/ph2d/diagnose_dataloader_action_normalization.py
```

用途：

- 走真实 OpenTau dataloader。
- 检查 raw state、normalized state、raw absolute actions、converted actions、normalized actions。
- 能发现 dataset root、pose slice、action representation、stats root 是否错配。

命令：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES= /data/OpenTau/.venv/bin/python \
  claude/ph2d/diagnose_dataloader_action_normalization.py \
  --config configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json \
  --samples-per-dataset 8
```

修复后关键结果：

```text
[combined]
normalized actions all time/dims: mean=-0.051388 std=0.871550 mean_sq=0.762240
normalized actions real timesteps: mean=-0.064607 std=0.900164 mean_sq=0.814470
```

解释：

- mean_sq 从之前的几百降到 1 附近。
- 说明 `ee_delta` action stats、strict sampler 起点、dataloader action conversion 已经对齐。

---

### 2.3 训练 debug stats

训练开始后 PI05 debug 输出：

```text
policy.normalized_actions: shape=(8, 50, 32) finite=1.000000 mean=-0.067930 std=0.825563 min=-6.343750 max=5.500000
model.noise: shape=(8, 50, 32) finite=1.000000 mean=0.006628 std=0.988547
model.u_t_target: shape=(8, 50, 32) finite=1.000000 mean=0.074558 std=1.288906
model.v_t_prediction: shape=(8, 50, 32) finite=1.000000 mean=0.033010 std=1.127146
```

解释：

- normalized action std 在 1 附近。
- noise std 在 1 附近。
- u_t_target std 在合理范围。
- 不再是 action normalization 爆炸。

训练早期 loss：

```text
step:50  total_loss:8.526 mse_loss:0.725 ce_loss:7.801 grad_norm:180.537
step:100 total_loss:6.928 mse_loss:0.629 ce_loss:6.298 grad_norm:86.034
```

后续 1k 附近：

```text
total_loss:1.640
mse_loss:0.141
ce_loss:1.499
grad_norm:1.161
```

解释：

- MSE 回到正常量级。
- grad norm 从 warmup 初期下降到稳定范围。
- 这证明之前的大 MSE 主要是 normalization/stats mismatch，不是模型结构问题。

---

## 3. PI05 训练命令

当前 strict 版训练 config：

```text
configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json
```

关键字段：

```json
{
  "root": "/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats",
  "sample_start_mask_key": "alignment.has_real_image_start",
  "action_representation": "ee_delta",
  "action_delta_pose_slices": [[0, 9], [10, 19]],
  "predict_response": true
}
```

训练命令：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0,1,2,3 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config_4gpu.yaml \
  --config_path configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json
```

当前跑通的 checkpoint 目录：

```text
/data/OpenTau/outputs/train/2026-05-17/10-43-41_pi05_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_mvm10/checkpoints/005000
/data/OpenTau/outputs/train/2026-05-17/10-43-41_pi05_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_mvm10/checkpoints/010000
/data/OpenTau/outputs/train/2026-05-17/10-43-41_pi05_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_mvm10/checkpoints/015000
/data/OpenTau/outputs/train/2026-05-17/10-43-41_pi05_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_mvm10/checkpoints/020000
```

---

## 4. Embedding 可视化命令和结果

主脚本：

```text
claude/vis/extract_vlm_embeddings.py
```

脚本做的事：

- 加载 PI05 checkpoint。
- 从 LeRobot dataset 直接读取 parquet 和 video frame。
- 走 PI05 VLM backbone。
- 取最后一层 VLM output embeddings。
- 按 `pool_mode` mean-pool。
- 保存 `embeddings.npz`、t-SNE 图和 `embedding_diagnostics.txt`。

常用 pool modes：

```text
first200
images
lang
all_prefix
```

当前 5k 小样本输出目录：

```text
/data/OpenTau/outputs/ph2d_h2r_mvm10_step005000_first200
```

当前 diagnostics：

```text
embeddings: (200, 2048)
source counts: {'human': 100, 'robot': 100}
embodiment counts: {'human_avp': 96, 'human_zed': 4, 'h1_inspire': 100}
coarse task counts: {'pick_soda_can_or_bottle': 50, 'pick_dynamixel_box': 50, 'pick_cube': 50, 'pour_chocolate': 50}
task unique: 16
response unique nonempty: 4
PCA50 explained variance: 0.9148
source silhouette PCA50: 0.0393
source linear probe PCA50 CV acc: 0.9700 +/- 0.0100
coarse task silhouette PCA50: 0.0205
```

解释：

- t-SNE 上看起来有混合，说明同任务/相似 action chunk 的监督对 representation 有影响。
- 但 source linear probe 仍然较高，说明 human/robot 图像域差异仍然可以被分类器识别。
- 不能只用全局 t-SNE 是否混合判断成功；更应该看同 response/task 内 human/robot 是否更靠近。

示例命令模板：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0 /data/OpenTau/.venv/bin/python claude/vis/extract_vlm_embeddings.py \
  --checkpoint /data/OpenTau/outputs/train/2026-05-17/10-43-41_pi05_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_mvm10/checkpoints/005000 \
  --normalization_checkpoint /data/OpenTau/outputs/train/2026-05-17/10-43-41_pi05_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_mvm10/checkpoints/005000 \
  --dataset_root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats \
  --source_label ph2d \
  --repo_id duzetao/ph2d_20dim_v21_video \
  --manifest /data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv \
  --filter_source human robot \
  --balance_by coarse_task_source \
  --num_samples 200 \
  --batch_size 4 \
  --pool_mode first200 \
  --prompt_from_response \
  --include_response \
  --force_predict_response \
  --output_dir /data/OpenTau/outputs/ph2d_h2r_mvm10_step005000_first200
```

后续建议：

- 5k/10k/20k 都跑同一个固定 protocol。
- 样本数从 200 提高到 400 或更多。
- 按 `response` 分组看 human/robot proximity，不只看 global t-SNE。

---

## 5. RoboCasa 安装和环境记录

### 5.1 代码和资产位置

RoboCasa 源码：

```text
/data/OpenTau/sim/robocasa
```

robosuite 源码：

```text
/data/OpenTau/sim/robosuite
```

离线 asset zip / 已解压资产：

```text
/data/OpenTau/sim/robocasa_asset_zips/robocase
```

RoboCasa 期望 asset 目录：

```text
/data/OpenTau/sim/robocasa/robocasa/models/assets
```

---

### 5.2 Demo dataset 下载和手动放置

为了跑：

```bash
python -m robocasa.demos.demo_tasks --render_offscreen
```

选择：

```text
PickPlaceCounterToCabinet
```

它需要下载：

```text
pretrain/atomic/PickPlaceCounterToCabinet/20250819/lerobot.tar
```

Box 链接：

```text
https://utexas.box.com/s/myhvbjtfii7at6itjepbivcuo1y8krbp
```

脚本期望解压后目录：

```text
/data/OpenTau/sim/robocasa/datasets/v1.0/pretrain/atomic/PickPlaceCounterToCabinet/20250819/lerobot
```

手动下载流程：

```bash
rm -f /data/OpenTau/sim/robocasa/datasets/v1.0/pretrain/atomic/PickPlaceCounterToCabinet/20250819/lerobot.tar

cd /data/OpenTau/sim/robocasa/datasets/v1.0/pretrain/atomic/PickPlaceCounterToCabinet/20250819
tar -xf lerobot.tar
```

解压后应有：

```text
meta/
data/
videos/
extras/
```

---

### 5.3 Asset 路径问题和解决

第一次 playback env spawn 时遇到：

```text
FileNotFoundError:
/data/OpenTau/sim/robocasa/robocasa/models/assets/objects/lightwheel/stool/Stool013/model.xml
```

原因：

- 离线 assets 已经下载在 `/data/OpenTau/sim/robocasa_asset_zips/robocase`。
- 但 RoboCasa 代码期望在 `robocasa/models/assets/...` 下面找。
- `models/assets/objects` 当时不存在。

解决方式：用软链接接上，不复制大文件。

已建立软链接：

```text
/data/OpenTau/sim/robocasa/robocasa/models/assets/objects/lightwheel -> /data/OpenTau/sim/robocasa_asset_zips/robocase/lightwheel
/data/OpenTau/sim/robocasa/robocasa/models/assets/objects/aigen_objs -> /data/OpenTau/sim/robocasa_asset_zips/robocase/aigen_objs
/data/OpenTau/sim/robocasa/robocasa/models/assets/objects/objaverse -> /data/OpenTau/sim/robocasa_asset_zips/robocase/objaverse
/data/OpenTau/sim/robocasa/robocasa/models/assets/textures -> /data/OpenTau/sim/robocasa_asset_zips/robocase/textures
/data/OpenTau/sim/robocasa/robocasa/models/assets/generative_textures -> /data/OpenTau/sim/robocasa_asset_zips/robocase/generative_textures
```

验证：

```bash
test -e /data/OpenTau/sim/robocasa/robocasa/models/assets/objects/lightwheel/stool/Stool013/model.xml && echo target_ok
```

---

### 5.4 Headless 服务器上的 GUI / pynput 问题

命令：

```bash
python -m robocasa.demos.demo_kitchen_scenes \
  --task PickPlaceCounterToCabinet \
  --robot GR1FixedLowerBody
```

在服务器上失败：

```text
ImportError: this platform is not supported:
failed to acquire X connection: Bad display name ""
```

原因：

- `demo_kitchen_scenes.py` import 了 `collect_demos.py`。
- `collect_demos.py` import 了 `enclosing_wall_render_wrapper.py`。
- 里面用了 `pynput.keyboard`。
- `pynput` 在 Linux 上需要 X server / `DISPLAY`。
- 服务器没有显示环境，所以 import 阶段失败。

结论：

- 这不是 RoboCasa env 坏了。
- 官方交互 demo 不适合当前 headless 服务器。
- 后续 GR1 smoke 要写自己的 offscreen 脚本，避免 import `pynput`。

---

### 5.5 `mink` / GR1 IK 依赖

最开始出现过 warning：

```text
Could not load the mink-based whole-body IK.
No module named 'mink'
```

GR1 默认 IK controller 需要 `mink`。如果后续再出现这个 warning，安装：

```bash
/data/OpenTau/.venv/bin/pip install mink==0.0.5
```

当前后续 run 中该 warning 已经不再出现，说明当前环境至少已经能通过这个依赖检查。

---

### 5.6 EGL / offscreen 渲染问题

最开始直接跑 offscreen 时出现：

```text
AttributeError: 'NoneType' object has no attribute 'eglQueryString'
```

检查发现：

```text
MUJOCO_GL=None
PYOPENGL_PLATFORM=None
ctypes.util.find_library("EGL") -> None
```

解决原则：

- 服务器 headless 跑 MuJoCo/RoboCasa offscreen 时要固定加：

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

如果还报 `eglQueryString`，需要系统 EGL loader：

```bash
apt-get update
apt-get install -y libegl1 libgles2 libglvnd0
```

验证：

```bash
/data/OpenTau/.venv/bin/python - <<'PY'
import ctypes.util
print("EGL", ctypes.util.find_library("EGL"))
PY
```

应看到类似：

```text
EGL libEGL.so.1
```

成功跑通命令：

```bash
cd /data/OpenTau/sim/robocasa
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
python -m robocasa.demos.demo_tasks --render_offscreen
```

成功日志：

```text
Initializing environment for PickPlaceCounterToCabinet...
Playing back episode: episode_000000
Instruction: Pick the cereal from the counter and place it in the cabinet.
Spawning environment...
Running episode...
Saved video to /tmp/robocasa_demo_tasks/video_0.mp4
```

这说明：

- RoboCasa 能 import。
- dataset 能读。
- kitchen assets 能找到。
- env 能 spawn。
- offscreen EGL render 正常。
- episode playback 能跑完并保存 mp4。

---

## 6. 当前 RoboCasa 状态和下一步

当前已经确认：

- RoboCasa official `demo_tasks --render_offscreen` 可以跑通。
- `PickPlaceCounterToCabinet` official demo dataset 已能播放。
- assets 路径已经接好。
- headless EGL 渲染已经可用。
- `GR1FloatingBody` 和 `GR1FixedLowerBody` 都能在 `PickPlaceCounterToCabinet` 里 reset/step。
- `GR1FixedLowerBody` 能拿到双手 EEF pose、gripper obs、四路相机图像。

GR1 smoke 新增文件：

```text
/data/OpenTau/claude/robocasa/gr1_eef.py
/data/OpenTau/claude/robocasa/smoke_gr1_env.py
/data/OpenTau/tests/scripts/test_robocasa_gr1_eef.py
```

`gr1_eef.py` 提供：

```text
GR1_EEF_DIM = 20
GR1_EEF_POSE_SLICES = [(0, 9), (10, 19)]
matrix_to_rot6d
rot6d_to_matrix
quat_wxyz_to_matrix
quat_xyzw_to_matrix
canonical_eef_vector
validate_canonical_eef
next_step_targets
default_response_for_task
```

单测命令：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python -m pytest tests/scripts/test_robocasa_gr1_eef.py -q
```

通过结果：

```text
4 passed
```

GR1 smoke 命令：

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

关键结果：

```text
robot: GR1FixedLowerBody
action_dim: 24
robot_arms: ["right", "left"]
robot_class: LeggedRobot
step_records: 3 steps, done=false, reward=0.0
```

可用相机 obs：

```text
robot0_agentview_left_image      224 x 224 x 3
robot0_agentview_right_image     224 x 224 x 3
robot0_eye_in_left_hand_image    224 x 224 x 3
robot0_eye_in_right_hand_image   224 x 224 x 3
```

可用 EEF / gripper obs：

```text
robot0_left_eef_pos
robot0_left_eef_quat
robot0_left_eef_quat_site
robot0_left_gripper_qpos
robot0_left_gripper_qvel
robot0_right_eef_pos
robot0_right_eef_quat
robot0_right_eef_quat_site
robot0_right_gripper_qpos
robot0_right_gripper_qvel
```

注意：GR1 的手眼相机不是 `robot0_eye_in_hand`，而是：

```text
robot0_eye_in_left_hand
robot0_eye_in_right_hand
```

所以 OpenTau GR1 config 里不能照搬 Panda/PandaOmron 的 `robot0_eye_in_hand`。

---

## 7. RoboCasa GR1FixedLowerBody fixed-base 修复

第一次直接创建 `GR1FixedLowerBody` env 时失败：

```text
ValueError: No "joint" with name mobilebase0_joint_mobile_yaw exists.
```

原因：

- RoboCasa `Kitchen._setup_model()` 默认先把 robot XML root 放到 `[10, 10, z]`。
- `Kitchen._reset_internal()` 再调用 `EnvUtils.set_robot_base()`，通过 `mobilebase0_joint_mobile_yaw/forward/side` 把机器人移动到任务 anchor。
- 这个逻辑适合 `PandaOmron` 和 `GR1FloatingBody` 这类有 mobile base joints 的机器人。
- `GR1FixedLowerBody` 使用 `NoActuationBase`，没有 `mobilebase0_joint_*`，所以 reset 崩溃。

对比验证：

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
PYTHONPATH=/data/OpenTau/sim/robocasa:/data/OpenTau/sim/robosuite:$PYTHONPATH \
/data/OpenTau/.venv/bin/python claude/robocasa/smoke_gr1_env.py \
  --task PickPlaceCounterToCabinet \
  --robot GR1FloatingBody \
  --offscreen \
  --steps 3 \
  --output-json /tmp/gr1_floating_smoke.json
```

`GR1FloatingBody` 可以通过 mobile base 分支，结果：

```text
action_dim: 34
robot_arms: ["right", "left"]
```

修复文件：

```text
/data/OpenTau/sim/robocasa/robocasa/environments/kitchen/kitchen.py
```

修复思路：

- 新增 `MOBILE_BASE_JOINT_NAMES`。
- 新增 `robot_model_has_mobile_base_joints(robot_model)`。
- 如果 robot 有 mobile base joints，保持 RoboCasa 原逻辑。
- 如果 robot 没有 mobile base joints：
  - 在 XML 编译前直接 `robot_model.set_base_xpos(init_robot_base_pos)`。
  - reset 时不再调用 `EnvUtils.set_robot_base()` / `EnvUtils.set_robot_to_position()`。
  - 若 episode meta 已提供 `init_robot_base_pos/init_robot_base_ori`，优先使用 meta 中的值。

这个补丁只影响 fixed-base robot 分支，不改变已有 mobile-base robot 的放置逻辑。

下一步进入计划里的 GR1 数据采集和转换：

```text
Phase 1：GR1 EEF Canonical Dataset Schema
Phase 2：GR1 Demo Collection
```

后续跑 RoboCasa 命令时默认使用：

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```
