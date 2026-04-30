# OpenTau Pi05 代码学习指南

## 1. 整体架构

```
PI05Policy (外层封装，数据预处理，推理接口)
  └── PI05FlowMatching (核心模型，loss 计算，flow matching)
        └── PaliGemmaWithExpertModel (双路 Transformer)
              ├── paligemma (2B VLM 骨干 — PaliGemma)
              │     ├── vision_tower (SigLIP 视觉编码器)
              │     └── language_model (Gemma 语言模型)
              ├── gemma_expert (300M 动作专家 — Gemma)
              ├── discrete_action_embedding (FAST token 嵌入层)
              └── da_head (离散动作分类头，输出 CE logits)
```

**三层架构的分工：**

- `PI05Policy`：面向训练/推理脚本的接口层。负责原始数据预处理（图片 resize、语言 tokenize、动作离散化），调用底层模型，管理 action queue。
- `PI05FlowMatching`：核心算法层。实现 flow matching 训练（采样噪声、插值、速度预测）和推理（Euler 去噪），计算 MSE + CE loss。
- `PaliGemmaWithExpertModel`：底层 Transformer 架构。管理 VLM 和 Expert 的参数冻结、KV cache 传递、梯度阻断。

---

## 2. 论文核心公式与代码对应

### 2.1 联合 Loss

论文公式：
```
L = H(x_{1:M}, f^lang_θ(o_t, lang)) + α · ||ω - a_{t:t+H} - f^a_θ(a^{τ,ω}_{t:t+H}, o_t, lang)||²
```

- 第一项 H(·) = **CE loss**（离散动作 token 的交叉熵）
- 第二项 = **MSE loss**（flow matching 速度预测误差）
- α = loss 权重比，配置中 `loss_weighting: {"MSE": 1, "CE": 1}`

代码位置：
- `scripts/train.py` 第74-76行：`losses = policy.forward(batch)` 返回 `{"MSE": ..., "CE": ...}`，加权合并
- `PI05FlowMatching.forward()` 约第1280-1290行：分别计算 MSE 和 CE

### 2.2 Flow Matching 训练

```
x_τ = τ · ω + (1 - τ) · actions      # 噪声-动作插值
u_t = ω - actions                      # 目标速度场
v_t = model(x_τ, τ, context)           # 模型预测速度
MSE_loss = ||u_t - v_t||²              # flow matching loss
```

- 时间采样：`τ ~ Beta(1.5, 1.0) × 0.999 + 0.001`，范围 [0.001, 1.0]
- 代码：`PI05FlowMatching.forward()` 第1134行起

### 2.3 Flow Matching 推理

```
x_1 = ω ~ N(0, I)                     # 从纯噪声开始
for step in range(num_steps):          # 默认 10 步
    v_t = model(x_t, t, context)       # 预测速度
    x_t += dt · v_t                    # Euler 积分, dt = -1/num_steps
x_0 ≈ actions                          # 最终得到动作
```

- 代码：`PI05FlowMatching.sample_actions()` 第1335行起
- 单步去噪：`denoise_step()` 第1438行起

### 2.4 知识隔离

VLM 的 KV cache 传给 Expert 时做 detach，阻断梯度回传：
```python
past_key_values[layer_idx]["key_states"] = past_key_values[layer_idx]["key_states"].detach()
past_key_values[layer_idx]["value_states"] = past_key_values[layer_idx]["value_states"].detach()
```

- 代码：`PaliGemmaWithExpertModel.forward()` 约第1232行
- 参数冻结：`set_requires_grad()` 控制 vision_tower 和 paligemma 的 requires_grad

---

## 3. 学习路线（由外到内，由简到难）

### 第一阶段：配置与训练入口（1-2天）

目标：理解训练流程骨架，知道数据怎么流进模型、loss 怎么算出来。

**阅读顺序：**

1. `configs/libero/reproduce_pi05_libero.json`
   - 完整训练配置，包含 policy 类型、预训练路径、loss 权重等
   - 对照阅读，理解每个超参含义

2. `src/opentau/policies/pi05/configuration_pi05.py` (~244行)
   - `PI05Config` 数据类，定义所有模型参数
   - 重点参数：
     - `chunk_size=50` — 一次预测的动作步数
     - `n_action_steps=50` — 实际使用的动作步数
     - `max_action_dim=32` — 最大动作维度
     - `num_steps=10` — flow matching 去噪步数
     - `discrete_action_max_length=32` — FAST token 最大长度
     - `freeze_vision_encoder=True` — 是否冻结视觉编码器
     - `train_expert_only=False` — 是否只训练 expert
     - `init_strategy` — 权重初始化策略 (no_init / full_he_init / expert_only_he_init)

3. `src/opentau/scripts/train.py` (~500行)
   - 训练主循环，核心逻辑：
     ```python
     losses = policy.forward(batch)                          # 第74行
     loss = sum(loss_weighting[k] * losses[k] for k in losses)  # 第76行
     accelerator.backward(loss)                              # 第79行
     ```
   - 支持 Accelerate/DeepSpeed 分布式训练

4. `src/opentau/configs/train.py`
   - `TrainPipelineConfig` 定义 `loss_weighting: dict[str, float]`

**检验标准：** 能说清楚从 config → 模型初始化 → 数据加载 → forward → loss → backward 的完整链路。

---

### 第二阶段：数据预处理（2-3天）

目标：理解原始数据如何变成模型输入的 tensor。

**阅读文件：** `src/opentau/policies/pi05/modeling_pi05.py` 第233行起 `PI05Policy` 类

**按顺序阅读方法：**

5. `__init__()` (~第233行)
   - 加载 FAST processor：`AutoProcessor.from_pretrained("physical-intelligence/fast")`
   - 获取 `discrete_action_vocab_size`
   - 创建 `PI05FlowMatching` 模型实例

6. `prepare_images()`
   - 输入：原始图片 tensor
   - 处理：resize 到 224×224（保持宽高比，padding），归一化到 [-1, 1]
   - 输出：图片 tensor + padding mask

7. `prepare_language()`
   - 输入：任务描述字符串
   - 处理：用 PaliGemma tokenizer 编码，包含任务 + 状态 + response prompt
   - 输出：token ids + attention mask

8. `prepare_discrete_actions()` ★ **官方未开源的关键部分**
   - 输入：连续动作序列
   - 处理：用 FAST processor 将连续动作编码为离散 token 序列
   - 输出：离散 token ids，padding 到 `discrete_action_max_length`
   - **FAST 不是 VQ-VAE**，是 Physical Intelligence 的专用压缩编码方案

9. `prepare_discrete_state()`
   - 输入：连续状态向量
   - 处理：量化到 256 个 bin（均匀分桶）
   - 输出：离散状态 token，作为文本输入的一部分

10. `forward(batch)`
    - 调用所有 prepare_* 方法
    - 将预处理结果传给 `self.model`（PI05FlowMatching）
    - 返回 `{"MSE": loss_mse, "CE": loss_ce}`

11. `sample_actions(batch)` / `select_action(batch)`
    - 推理路径，使用 action queue 管理多步输出

**检验标准：** 对任意一个 batch，能手动追踪每个字段（images, language, state, actions）经过预处理后的 shape 和值域。

---

### 第三阶段：核心模型 PI05FlowMatching（3-5天）★ 最重要

目标：逐行理解 flow matching 训练和推理的完整实现。

**阅读文件：** `modeling_pi05.py` 第861行起 `PI05FlowMatching` 类

**按顺序阅读：**

12. `__init__()` (~第861行)
    - `paligemma_with_expert`：双塔模型
    - `action_in_proj` / `action_out_proj`：动作投影层（float32 精度）
    - `time_mlp_in` / `time_mlp_out`：时间嵌入 MLP

13. `embed_prefix()` (~第981行) — VLM 分支的嵌入
    - 图片 → SigLIP vision tower → image embeddings
    - 语言 → PaliGemma LM → language embeddings
    - 离散动作 → discrete_action_embedding → DA embeddings
    - 可选 response → response embeddings
    - **全部拼接**成 prefix embedding 序列

14. `embed_suffix()` (~第1077行) — Expert 分支的嵌入
    - 正弦位置编码：`create_sinusoidal_pos_embedding()`
    - 时间 τ → sinusoidal encoding → swish → linear → AdaRMS 调制参数
    - 动作 x_τ → action_in_proj → action embeddings
    - 返回 suffix embedding + AdaRMS conditioning

15. `forward()` (~第1134行) ★★★ **训练核心，逐行必读**
    ```
    步骤 1: embed_prefix() → VLM 处理图片、语言、离散动作
    步骤 2: 采样噪声 ω ~ N(0,I)
    步骤 3: 采样时间 τ ~ Beta(1.5, 1.0) × 0.999 + 0.001
    步骤 4: 插值 x_τ = τ × ω + (1-τ) × actions
    步骤 5: 处理 delay（实时推理时冻结前几步动作）
    步骤 6: embed_suffix(x_τ, τ) → Expert 嵌入
    步骤 7: PaliGemmaWithExpert.forward(prefix, suffix) → 预测
    步骤 8: action_out_proj → 得到预测速度 v_t
    步骤 9: 目标速度 u_t = ω - actions
    步骤 10: MSE loss = F.mse_loss(u_t, v_t)，mask 掉 frozen 和 padded 的动作
    步骤 11: CE loss = CrossEntropy(da_logits, da_targets)，自回归离散动作
    步骤 12: 可选 response CE loss
    返回: {"MSE": mse_loss, "CE": ce_loss}
    ```

16. `sample_actions()` (~第1335行) — 推理去噪
    ```
    x_1 = noise ~ N(0,I)
    dt = -1/num_steps  (从 t=1 回到 t=0)
    for i in range(num_steps):
        t = 1 - i/num_steps
        v_t = denoise_step(x_t, t, prefix_cache)
        x_t = x_t + dt * v_t
    return x_0  (去噪后的动作)
    ```
    - 支持 action_prefix（续接上一个 chunk 的末尾动作）
    - 支持 delay（实时推理的延迟处理）

17. `denoise_step()` (~第1438行)
    - embed_suffix(x_t, t) → Expert 嵌入
    - 用 VLM 的 prefix KV cache 做交叉注意力
    - action_out_proj → 输出速度 v_t

**检验标准：** 能在白板上画出 forward 的完整数据流图，标注每个 tensor 的 shape 变化。

---

### 第四阶段：VLM + Expert 双塔（2-3天）

目标：理解 PaliGemma 和 Expert 的交互方式，特别是知识隔离机制。

**阅读文件：** `src/opentau/policies/pi05/paligemma_with_expert.py`

18. `PaliGemmaWithExpertConfig`
    - `freeze_vision_encoder`：冻结 SigLIP
    - `train_expert_only`：冻结整个 PaliGemma
    - `discrete_action_vocab_size`：FAST 词表大小

19. `PaliGemmaWithExpertModel.__init__()`
    - `self.paligemma`：PaliGemmaForConditionalGeneration
    - `self.gemma_expert`：GemmaForCausalLM
    - `self.discrete_action_embedding`：nn.Embedding
    - `self.da_head`：nn.Linear → 离散动作 logits

20. `set_requires_grad()` — 知识隔离（参数冻结）
    ```python
    if freeze_vision_encoder:
        self.paligemma.vision_tower.eval()
        for params in self.paligemma.vision_tower.parameters():
            params.requires_grad = False
    if train_expert_only:
        self.paligemma.eval()
        for params in self.paligemma.parameters():
            params.requires_grad = False
    ```

21. `train()` 方法重写
    - 保持被冻结的模块始终处于 eval 模式（BN/Dropout 不变）

22. `forward()` — 核心前向传播
    - VLM 处理 prefix → 得到 KV cache
    - **梯度阻断** (~第1232行)：
      ```python
      for layer_idx in past_key_values:
          past_key_values[layer_idx]["key_states"] = ...detach()
          past_key_values[layer_idx]["value_states"] = ...detach()
      ```
    - Expert 利用 detach 后的 KV cache 做交叉注意力
    - Expert 输出 → action_out_proj (连续动作) + da_head (离散动作 logits)

23. 嵌入方法
    - `embed_image()` → SigLIP 视觉嵌入
    - `embed_language_tokens()` → PaliGemma 语言嵌入
    - `embed_discrete_actions()` → FAST token 嵌入

**检验标准：** 能解释清楚为什么要 detach KV cache，以及 train_expert_only 和 freeze_vision_encoder 两个开关分别影响哪些参数。

---

### 第五阶段：辅助模块（按需阅读）

| 文件 | 内容 | 什么时候读 |
|------|------|-----------|
| `datasets/lerobot_dataset.py` | 数据加载，batch 结构定义 | 需要理解 batch 字段含义时 |
| `datasets/dataset_mixture.py` | 多数据集混合采样 | 做 co-training 实验时 |
| `datasets/transforms.py` | 数据增强 | 改数据预处理时 |
| `optim/optimizers.py` | AdamW 配置 | 调学习率时 |
| `optim/schedulers.py` | Cosine warmup 调度器 | 调训练策略时 |
| `policies/normalize.py` | Normalize/Unnormalize | 理解动作归一化(MEAN_STD/MIN_MAX)时 |
| `policies/factory.py` | `make_policy()` 工厂函数 | 理解模型如何被实例化时 |
| `policies/pi0/` | Pi0 实现 | 和 Pi05 对比差异时 |
| `scripts/eval.py` | 评估脚本 | 跑评估时 |
| `envs/libero.py` | LIBERO 仿真环境 | 做仿真评估时 |

---

## 4. 关键代码位置速查表

| 概念 | 文件 | 位置 |
|------|------|------|
| 模型配置定义 | `policies/pi05/configuration_pi05.py` | `PI05Config` 类 |
| FAST processor 加载 | `policies/pi05/modeling_pi05.py` | `PI05Policy.__init__` ~第269行 |
| 图片预处理 | 同上 | `prepare_images()` |
| 语言编码 | 同上 | `prepare_language()` |
| FAST 离散动作编码 | 同上 | `prepare_discrete_actions()` |
| 状态离散化(256 bin) | 同上 | `prepare_discrete_state()` |
| 训练 forward | 同上 | `PI05FlowMatching.forward()` ~第1134行 |
| 噪声采样 | 同上 | forward 内 `torch.randn_like` |
| 时间采样 Beta(1.5,1) | 同上 | forward 内 Beta 分布采样 |
| 插值 x_τ | 同上 | forward 内 `τ * noise + (1-τ) * actions` |
| MSE loss 计算 | 同上 | forward 内 `F.mse_loss` ~第1280行 |
| CE loss 计算 | 同上 | forward 内 CrossEntropy ~第1288行 |
| 推理去噪(10步Euler) | 同上 | `sample_actions()` ~第1335行 |
| 单步去噪 | 同上 | `denoise_step()` ~第1438行 |
| 时间嵌入(正弦) | 同上 | `create_sinusoidal_pos_embedding()` |
| Attention mask | 同上 | `make_att_2d_masks()` |
| VLM+Expert 模型 | `policies/pi05/paligemma_with_expert.py` | `PaliGemmaWithExpertModel` |
| 知识隔离(参数冻结) | 同上 | `set_requires_grad()` |
| 知识隔离(梯度阻断) | 同上 | `forward()` ~第1232行 detach |
| 离散动作分类头 | 同上 | `da_head` Linear 层 |
| 训练主循环 | `scripts/train.py` | 第74-79行 |
| Loss 加权配置 | `configs/train.py` | `TrainPipelineConfig.loss_weighting` |

---

## 5. 实践建议

### 5.1 跑一遍 forward 看 shape

写一个小脚本，构造 dummy batch，跑单步 forward：
```python
# 伪代码思路
from opentau.policies.pi05 import PI05Policy, PI05Config
config = PI05Config(...)
policy = PI05Policy(config)
dummy_batch = {...}  # 按 lerobot_dataset 的格式构造
losses = policy.forward(dummy_batch)
print(losses)  # {"MSE": tensor(...), "CE": tensor(...)}
```

### 5.2 画数据流图

建议用纸笔画出：
```
batch
  ├── images → prepare_images() → [B, N_img, 3, 224, 224]
  ├── language → prepare_language() → [B, seq_len] token ids
  ├── state → prepare_discrete_state() → [B, state_dim] discrete bins
  ├── actions → prepare_discrete_actions() → [B, da_max_len] FAST tokens
  └── actions (float) → flow matching 训练目标
       │
       ▼
  embed_prefix() → prefix_embeds [B, L_prefix, D]
       │
       ▼ (VLM forward → KV cache → detach)
       │
  embed_suffix(x_τ, τ) → suffix_embeds [B, L_suffix, D]
       │
       ▼ (Expert forward with cross-attention to prefix)
       │
  ├── action_out_proj → v_t [B, chunk_size, action_dim] → MSE loss
  └── da_head → logits [B, da_max_len, vocab_size] → CE loss
```

### 5.3 对比 Pi0 和 Pi05

`policies/pi0/` 有 Pi0 的实现，对比两者差异能加深理解：
- Pi0 只有 flow matching（连续动作），没有 FAST 离散动作
- Pi05 加入了离散动作路径和知识隔离
- Pi05 有 response 预测（高层子任务文本）

### 5.4 关注论文 vs 代码的差异

论文描述的是完整训练流程（预训练 280k 步 + 后训练 80k 步），但 OpenTau 作为开源实现可能在某些细节上有差异。阅读时注意：
- 预训练阶段 α=0（只有 CE loss），后训练阶段 α=10（CE + MSE）
- 代码中 `loss_weighting` 默认 `{"MSE": 1, "CE": 1}`，可按需调整
- 初始化策略 `init_strategy` 对应论文中"action expert 从随机初始化开始"
