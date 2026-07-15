# PH2D H2R Embedding Alignment Experiment Series

## 目标

这个系列的目标不是先追求 t-SNE 图好看，而是把 human/robot embedding 不能融合的原因拆成可验证的控制变量。

当前观察是：

- PH2D human 和 robot 场景本身不同，视觉域差异很强。
- 当前 canonical prompt/response 只让任务级语言一致，不能保证逐帧阶段语义一致。
- PI05 默认 `state_type="discrete"`，会把 state 拼进 prompt：`Task: ..., State: ...`。
- 之前的 no-fast-CE 实验只是把 FAST action CE 权重设成 0，但 discrete action token 仍进入 VLM prefix。
- flow matching MSE 之前的 VLM KV cache 会 detach，所以 MSE 不直接训练 VLM prefix embedding。

因此后续实验要从最容易融合的设定开始，然后逐步把真实图像、真实 state、FAST action token 和 MSE action 监督加回来。

## 实验矩阵

| ID | 名称 | 图像输入 | state 输入 | response CE | discrete action token 输入 | FAST CE | flow MSE | 目的 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | constant image + zero state + response-only | 常量图 | zero state | 开 | 关 | 关 | 关 | 最强 sanity check。若这里都不混，优先检查实现或可视化。 |
| E1 | real image + zero state + response-only | 真实图 | zero state | 开 | 关 | 关 | 关 | 单独测试视觉域差异是否足以分开 human/robot。 |
| E2 | real image + real state + response-only | 真实图 | 真实 state | 开 | 关 | 关 | 关 | 测试 state 是否泄露 source/domain。 |
| E3 | real image + real state + response + FAST CE | 真实图 | 真实 state | 开 | 开 | 开 | 关 | 测试 FAST action token/CE 是否让 VLM 保留 source 差异。 |
| E4 | full 6E control | 真实图 | 真实 state | 开 | 开 | 开 | 开 | 当前 6E 完整训练对照组。 |
| E5 | stage/subtask response | 真实图 | 真实 state | 阶段级 response | 可开/关 | 可开/关 | 可开 | 等阶段标签做好后再做。 |

## 预期判断

- 如果 E0 不混：配置、训练路径或可视化流程有问题。
- 如果 E0 混、E1 分开：真实图像的域差异是主因。
- 如果 E1 混、E2 分开：state 是强 source/domain 泄露。
- 如果 E2 混、E3 分开：FAST action token 或 FAST CE 是主因。
- 如果 E3 接近 E4：flow MSE 对 VLM embedding 分离不是主因，符合 PI05 训练中 VLM cache detach 的结构。

## 固定训练设置

所有 E0-E4 使用：

- base checkpoint: `/data/TensorAuto_pi05_base`
- dataset root: `/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response`
- split: `train_shared_human` 和 `train_shared_robot`
- mixture weight: human 0.5 / robot 0.5
- prompt mapping: `prompt -> response`
- response mapping: `response -> response`
- 初始 smoke run: `steps=5000`, `save_freq=5000`

## 固定可视化协议

每个 checkpoint 至少跑：

- `first200`: 接近 H2R 图 5 的 fixed protocol。
- `images`: 纯视觉 token pool。
- `lang`: language token final hidden state。
- `all_prefix`: image + lang + response prefix。
- 一个 task-slice dense trajectory，例如 `pour_chocolate`，每条 episode 多取 frame。

数字优先级：

1. source linear probe acc
2. source silhouette in PCA50 space
3. cross-source same-task nearest neighbor
4. t-SNE 只作为直观展示

## 控制性子任务探针

在 `/data/subtask.jsonl` 完成粗子任务标注后，新增一个更小、更干净的诊断集：

- 20 个 episode
- 10 个 human + 10 个 robot
- 每个 episode 4 个粗阶段：approach / grasp / move / place

这个探针不追求训练效果，目标只是回答一个问题：

> 在尽量消掉图像和 state 干扰后，VLM 最后一层的语言表示能不能把 human/robot 同一子任务拉近。

### 推荐跑法

1. 先只做冻结特征抽取，不训练。
2. 图像和 state 先固定掉：
   - `constant_image_inputs=true`
   - `zero_state_inputs=true`
3. 响应文本直接用现成的 subtask response 数据根：
   - `/data/ph2d/duzetao/ph2d_20dim_v21_all_subtask_response`
4. 保持原始 prompt 和 canonical prompt 两套对照：
   - 原始 prompt + `response=subtask_response`
   - canonical prompt + `response=subtask_response`
5. 先看语言侧，再看完整 prefix：
   - `pool_mode=lang`
   - `pool_mode=all_prefix`
6. 如果 checkpoint 已经预测 response，再补一个 `include_response=true` 版本。
7. 用这个 split 文件只抽这 20 个 episode：
   - `claude/ph2d/subtask_probe_split.json`
   - `--split_file claude/ph2d/subtask_probe_split.json --split_name probe_subtask`

### 采样协议

- 每个 segment 不要只取起点，建议均匀采 3-5 个 frame。
- 总点数尽量到 200-400，避免 t-SNE 因样本太少而不稳定。
- 先用相同的 segment 粒度比较 human/robot，不要混进其它 task。

### 评价顺序

1. source silhouette
2. source linear probe acc
3. same-subtask cross-source nearest neighbor
4. t-SNE 仅作辅助展示

### 预期解释

- 如果 `lang` 已经混，说明预训练语言空间本身就有跨本体对齐。
- 如果 `lang` 混、但 `all_prefix` 分开，说明图像或 state 在拉开表示。
- 如果 canonical prompt 比原始 prompt 更混，说明 prompt wording 是关键变量。
- 如果这组控制探针都不混，就不要急着继续加训练变量，先修数据分布对齐。

## 训练命令模板

两卡 smoke run:

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0,1 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --config_path configs/ph2d/train_ph2d_align_E0_constant_image_zero_state_response_only_pi05.json
```

六卡正式 run:

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config_6gpu.yaml \
  --config_path configs/ph2d/train_ph2d_align_E4_full_6E_pi05.json
```
