# PH2D H2R 严格采样版改动记录

这个文档用于把当前服务器的改动同步到另一台训练服务器。

## 目标

新的数据处理流程会把 human episode 用 MVM-DTW 对齐到同任务 robot 的时间长度：

- robot action/video 不变
- human action 用 DTW 后的 source frame 重新采样
- human video 用 nearest source frame 重新编码
- human/robot state 都按 previous action 重建

严格训练时不希望模型从 human 的重复图像帧开始采样，所以增加一个可选的 dataset start mask：

```json
"sample_start_mask_key": "alignment.has_real_image_start"
```

这个 mask 只限制一个 training sample 的起始帧。action chunk、observation history 仍然可以查询完整 episode，所以不会把 episode 数据截断。

## 严格采样是否只影响 human

实际效果上主要影响 human。

- human 对齐后有些 row 是为了拉长时间轴产生的重复 nearest image，因此 `alignment.has_real_image_start` 不是全 True。
- robot 是 passthrough，`alignment.has_real_image_start=True` 对所有 row 成立，所以配置同一个 mask key 不会过滤 robot 起点。

## 需要同步的代码文件

核心训练代码：

- `src/opentau/configs/default.py`
  - `DatasetConfig` 新增 `sample_start_mask_key: str | None = None`
- `src/opentau/datasets/factory.py`
  - 创建 `LeRobotDataset` 时把 `sample_start_mask_key` 透传进去
- `src/opentau/datasets/lerobot_dataset.py`
  - `LeRobotDataset.__init__` 新增参数
  - 根据 boolean column 生成 `sample_start_indices`
  - `__len__` 返回可采样起点数量
  - `__getitem__` 先把可见 index 映射回原始 row index，再执行原来的 action chunk / video / state 查询
- `src/opentau/datasets/compute_stats.py`
  - 修正 stats 校验：`alignment.has_real_image_start` 名字里有 `image`，但不是图像特征，不能按 `(3,1,1)` 图像 stats 校验
- `src/opentau/scripts/prepare_delta_action_stats.py`
  - 新增 `--sample-start-mask-key`
  - strict 训练时 action stats 必须和训练 sampler 使用同一批起始帧，否则 normalized MSE 可能异常偏大

数据处理脚本：

- `claude/ph2d/build_human_to_robot_aligned_v21.py`
  - 生成 aligned v2.1 数据
  - rot6d 重采样使用 `rot6d -> SO(3) matrix -> Slerp -> rot6d`
  - 输出 `alignment.has_real_image_start`

测试：

- `tests/datasets/test_lerobot_sample_start_mask.py`
- `tests/datasets/test_compute_stats_shape_validation.py`
- `tests/scripts/test_build_human_to_robot_aligned_v21.py`

## 推荐同步方式

如果另一台服务器代码版本和当前一致，最简单是直接拷贝这些文件。

也可以在当前服务器生成 patch：

```bash
cd /data/OpenTau
git diff -- \
  src/opentau/configs/default.py \
  src/opentau/datasets/factory.py \
  src/opentau/datasets/lerobot_dataset.py \
  src/opentau/datasets/compute_stats.py \
  src/opentau/scripts/prepare_delta_action_stats.py \
  > /data/ph2d_h2r_strict_sampler.patch
```

注意：`claude/ph2d/build_human_to_robot_aligned_v21.py` 和新增测试文件可能是 untracked，需要单独拷贝或打包。

## 数据处理顺序

严格版 global response + ee_delta 训练推荐顺序如下：

1. 从原始 v2.1 PA 数据生成 human-to-robot 对齐数据：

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

2. 给 aligned 数据加统一的 global response：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python claude/ph2d/build_all_global_response_dataset.py \
  --src_root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10 \
  --dst_root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --manifest /data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv \
  --coarse_tasks pick_cube pick_dynamixel_box pick_soda_can_or_bottle pour_chocolate \
  --overwrite
```

3. 基于 aligned + response 数据重新计算 ee_delta action stats：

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

这一步很关键：strict 训练只会从 `alignment.has_real_image_start=True` 的 row 作为 sample 起点，因此 delta action 的 mean/std 也必须只用这些起点计算。否则 stats 会把 human 对齐后产生的大量插值 row 也当作起点，std 可能被压小，训练时 normalized action target 会变得很大，表现为开局 MSE 异常偏大。

## 训练配置

已新增配置：

```text
configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json
```

关键字段：

```json
{
  "root": "/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats",
  "sample_start_mask_key": "alignment.has_real_image_start",
  "data_features_name_mapping": {
    "camera0": "observation.images.left",
    "state": "observation.state",
    "actions": "action",
    "prompt": "task",
    "response": "response"
  }
}
```

启动训练：

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0,1,2,3 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config_4gpu.yaml \
  --config_path configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json
```

## 验证命令

同步代码后建议先跑：

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python -m pytest \
  tests/datasets/test_lerobot_sample_start_mask.py \
  tests/datasets/test_compute_stats_shape_validation.py \
  tests/scripts/test_prepare_delta_action_stats.py \
  tests/scripts/test_build_human_to_robot_aligned_v21.py \
  -q
```

当前服务器上这几个测试已经通过。
