# VLM Embedding t-SNE 分析

## 目标

复现 h2r 论文 Figure 5: 验证 human 和 robot 数据在 VLM (PaliGemma) 最后一层的 visual token 表征是否在 t-SNE 中能够融合。

## 原理

```
输入 (images + language prompt + state)
        ↓
  embed_prefix()
    ├─ SigLIP 编码图像 → 256 个 image tokens (每张图)
    └─ embed language tokens → N 个 language tokens
    → 拼接成 prefix_embs (B, seq_len, 2048)
        ↓
  PaliGemmaWithExpert.forward(inputs_embeds=[prefix_embs, None])
    ├─ 18 层 Transformer (PaliGemma 2B)
    └─ 最后一层 RMSNorm
    → prefix_out (B, seq_len, 2048)   ← 这就是 VLM 最后一层输出
        ↓
  Mean-pool 前 200 个 token (带 padding mask)
    → embedding (B, 2048)
        ↓
  t-SNE 可视化
```

## 当前进度

### 已完成

1. **模型加载** ✅
   - 手动构造 PI05Config 绕过 draccus 解析 (checkpoint config.json 有旧字段)
   - 加载 `/data/pi05_base/model.safetensors` 权重
   - 4 个 missing keys 是 discrete action 相关的 (不影响 VLM embedding 提取):
     - `paligemma.model.language_model.embed_tokens.weight` (和 lm_head 共享)
     - `discrete_action_embedding.weight`
     - `da_head.weight`, `da_head.bias`

2. **Embedding 提取核心逻辑** ✅
   - `extract_vlm_embeddings()` 函数已实现并验证模型 forward 可以跑通
   - 数据流: batch → normalize → prepare_images/language → embed_prefix → VLM forward → mean-pool

3. **数据读取** ✅
   - `SimpleDatasetReader` 直接读 LeRobot v2.1 格式 (不依赖 LeRobotDataset 避免 TrainPipelineConfig 依赖)
   - 支持从 parquet 读 state/action/task_index, 从 mp4 解码图像帧

4. **可视化** ✅
   - `plot_tsne()`: 单数据集, 按 task 着色
   - `plot_tsne_multi_source()`: 多数据集, 按 source (human/robot) 用不同 marker 区分
   - 保存 raw embeddings 到 .npz 方便后续分析

### 待解决

1. **视频解码可能的问题**: `torchvision.io.read_video` 用 pts 模式可能帧号不准, 已加了 fallback (读全部帧取 index, 或用 cv2)。如果遇到问题可以换用 `torchcodec` 或 `decord`。

2. **数据归一化**: `policy.normalize_inputs(batch)` 需要 dataset_stats。当前 PI05Policy 用 `init_strategy="no_init"` 构造, 如果 normalizer 需要统计量会报错。
   - **解决方案**: 跳过 normalize_inputs, 或手动加载 stats。state 用的是 MEAN_STD 归一化, 对于 embedding 提取影响不大 (因为我们主要看的是 image + language 的表征, state 只是 language prompt 的一部分)。
   - 或者简单起见, 直接把 normalize_inputs 改为 identity (不归一化 state), 图像已经在 prepare_images 中做了 [0,1]→[-1,1] 的变换。

3. **缺少 robot 数据**: 当前只有 `ph2d` (human hand)。需要准备一份 robot 数据才能做 human vs robot 的对比。


## 使用方法

### 环境准备

```bash
cd /data/OpenTau
# 如果还没创建 venv:
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -e "." scikit-learn matplotlib
```

### 运行

```bash
source .venv/bin/activate

# 1. 仅 human 数据 (按 task 着色, 验证流程)
python claude/vis/extract_vlm_embeddings.py \
    --checkpoint /data/pi05_base \
    --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21_video \
    --source_label human \
    --num_samples 200 \
    --batch_size 4 \
    --output_dir outputs/tsne_analysis

# 2. human + robot 对比 (需要先准备 robot 数据)
python claude/vis/extract_vlm_embeddings.py \
    --checkpoint /data/pi05_base \
    --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21_video /path/to/robot_data \
    --source_label human robot \
    --num_samples 200 \
    --batch_size 4 \
    --output_dir outputs/tsne_human_vs_robot

# 3. 对比不同 checkpoint (预训练 vs 微调)
python claude/vis/extract_vlm_embeddings.py \
    --checkpoint /path/to/finetuned_checkpoint \
    --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21_video \
    --source_label human \
    --num_samples 200 \
    --output_dir outputs/tsne_finetuned
```

### 输出

```
outputs/tsne_analysis/
├── tsne_human_by_task.png       # 按 task 着色的 t-SNE
├── tsne_by_source.png           # 按 source (human/robot) 着色
├── tsne_human_vs_robot.png      # 多源对比 (human ○ vs robot △)
└── embeddings.npz               # 原始 embeddings, 可以自己加载再分析
```

### 加载保存的 embeddings 做更多分析

```python
import numpy as np
data = np.load("outputs/tsne_analysis/embeddings.npz", allow_pickle=True)
embeddings_0 = data["embeddings_0"]   # (N, 2048)
tasks_0 = data["tasks_0"]             # (N,) strings
sources_0 = data["sources_0"]         # (N,) strings
```


## 可能需要调试的点

### 1. normalize_inputs 报错 (缺少 dataset_stats)

如果报 `KeyError` 或 stats 相关错误, 在 `extract_vlm_embeddings()` 中注释掉 `batch = policy.normalize_inputs(batch)`:

```python
# batch = policy.normalize_inputs(batch)  # 跳过, 因为没有 dataset_stats
```

图像归一化在 `prepare_images` 中已经做了 (`img * 2.0 - 1.0`), 所以跳过 normalize_inputs 对图像没有影响。State 的归一化会影响 language prompt 中的 state string (因为 `prepare_discrete_state` 需要 state 在 [-1, 1] 范围), 但对 embedding 分析来说影响不大。

### 2. 视频帧解码不准确

如果图像看起来不对 (全黑或帧不对), 可以:
- 安装 `pip install decord` 并改用 decord 解码
- 或者安装 `pip install opencv-python` 用 cv2 fallback

### 3. 内存不足

- 减小 `--batch_size` (建议从 2 开始)
- 减小 `--num_samples`
- 模型加载时 `policy.to(dtype=torch.bfloat16)` 已经使用了半精度


## 关键代码位置参考

| 内容 | 文件 | 行号 |
|------|------|------|
| PI05Policy 类 | `src/opentau/policies/pi05/modeling_pi05.py` | 233-675 |
| prepare_images | 同上 | 728-782 |
| prepare_language | 同上 | 784-825 |
| embed_prefix (SigLIP + language embed) | 同上 | 981-1075 |
| VLM forward (18 层 Transformer) | `src/opentau/policies/pi05/paligemma_with_expert.py` | 345-495 |
| embed_image (SigLIP) | 同上 | 300-313 |
| PI05Config | `src/opentau/policies/pi05/configuration_pi05.py` | 38-244 |

## 后续计划

1. **先跑通 human-only t-SNE** → 验证不同 task 是否在 embedding space 中有聚类
2. **准备 robot 数据** → 需要 LeRobot v2.1 格式的 robot 操作数据
3. **human vs robot t-SNE 对比** → 复现 h2r Figure 5
4. **不同预训练数据量对比** → h2r 论文的核心发现: 更多样的预训练数据使 human/robot embedding 更融合
5. **设计后续实验** → 基于 t-SNE 结果, 研究如何改进 VLA 使其更好地利用 human+robot 混合数据


## 数据说明

### ph2d 数据集 (human hand)
- 路径: `/data/ph2d/duzetao/ph2d_20dim_v21_video`
- robot_type: `human_hand`
- 1798 episodes, 35 tasks, 416536 frames
- state: 20 维 (左右手各 xyz + rot6d + gripper)
- 2 个相机: `observation.images.left`, `observation.images.right`

### pi05_base checkpoint
- 路径: `/data/pi05_base`
- PaliGemma-2B (VLM) + Gemma-300M (action expert)
- hidden_dim: 2048, 18 layers
- 期望 3 个相机 + 32 维 state/action (会自动 pad)
