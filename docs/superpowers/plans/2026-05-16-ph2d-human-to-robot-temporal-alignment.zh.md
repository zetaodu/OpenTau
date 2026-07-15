# PH2D Human-to-Robot 时序对齐数据处理实现计划

**目标：** 做一条新的 PH2D 数据处理流程：robot episode 保持源数据不变，human episode 通过 MVM-DTW 在时间轴上靠近同任务 robot 的长度分布；图像只取最近的真实帧；训练时只从真实图像对应的行作为起始观测帧采样。

**总体思路：** 不直接改原始 PH2D 转换脚本，而是新增一个独立脚本，读取已有的 LeRobot v2.1 PH2D 数据集，写出一个新的 v2.1 数据集。robot 数据直接复制；human 数据用 MVM-DTW 生成新的时间映射，并保存对齐 metadata。OpenTau 侧只加一个很小的采样 mask 功能，让 sampler 只从 `alignment.has_real_image_start=True` 的行开始取样，但 action chunk 仍然从完整重采样后的 episode 里取。

**技术栈：** Python、pandas/parquet、NumPy、dtw-python、OpenTau `LeRobotDataset`、LeRobot v2.1 metadata。

---

## 要新增或修改的文件

- 新增：`/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`
  - 从 v2.1 PH2D 数据集生成新的 H2R-aligned v2.1 数据集。
  - robot 不变。
  - human 用 MVM-DTW 对齐到同任务 robot 的长度分布。
  - 每行新增：
    - `alignment.source_frame_float`
    - `alignment.source_frame_nearest`
    - `alignment.has_real_image_start`
    - `alignment.target_length`
    - `alignment.target_robot_episode`
    - `alignment.method`

- 新增：`/data/OpenTau/tests/scripts/test_build_human_to_robot_aligned_v21.py`
  - 测试 target length 采样、nearest 图像 mask、MVM-DTW 映射单调性、robot passthrough。

- 修改：`/data/OpenTau/src/opentau/datasets/lerobot_dataset.py`
  - 增加可选的 start-row mask 支持。
  - 如果配置了 `sample_start_mask_key`，`__len__` 和 `__getitem__` 只暴露 mask 为 True 的行。

- 修改：`/data/OpenTau/src/opentau/configs/default.py`
  - 在 `DatasetConfig` 里加：
    ```python
    sample_start_mask_key: str | None = None
    ```

- 修改：`/data/OpenTau/src/opentau/datasets/factory.py`
  - 把 `sample_start_mask_key` 传给 `LeRobotDataset`。

- 新增：`/data/OpenTau/tests/datasets/test_lerobot_sample_start_mask.py`
  - 测试 dataset 只从 mask 为 True 的行采样，但 action chunk 仍然能跨完整 episode 索引取。

- 新增：`/data/OpenTau/claude/ph2d/validate_h2r_aligned_dataset.py`
  - 检查生成后的数据：
    - human/robot 长度分布
    - 图像重复率
    - 最大连续重复图像长度
    - 有效起始帧数量

- 新增：`/data/OpenTau/configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json`
  - 新的训练配置。

---

## 任务 1：新增纯工具函数

**目的：** 先把不依赖真实数据集的核心函数写出来并测试。

**文件：**
- 新增：`/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`
- 新增测试：`/data/OpenTau/tests/scripts/test_build_human_to_robot_aligned_v21.py`

### Step 1：写测试

测试内容：

```python
def test_nearest_real_image_mask_marks_first_use_only():
    mod = load_module()
    source_float = np.array([0.0, 0.2, 0.7, 1.1, 1.8, 1.9, 2.4], dtype=np.float32)
    nearest, mask = mod.nearest_frame_indices_and_first_use_mask(source_float, source_len=3)
    assert nearest.tolist() == [0, 0, 1, 1, 2, 2, 2]
    assert mask.tolist() == [True, False, True, False, True, False, False]
```

含义：

- 多个新时间点可能映射到同一张原图。
- 只有第一次使用这张图的行可以作为训练起点。
- 后续重复图像行不能作为训练起点，但仍然保留在 episode 里给 action chunk 使用。

### Step 2：实现核心函数

需要实现：

```python
def linear_resample(values: np.ndarray, target_len: int) -> np.ndarray:
    ...

def normalize_xyz_for_alignment(xyz: np.ndarray) -> np.ndarray:
    ...

def active_xyz(action: np.ndarray, hand: str) -> np.ndarray:
    ...

def nearest_frame_indices_and_first_use_mask(source_frame_float: np.ndarray, source_len: int) -> tuple[np.ndarray, np.ndarray]:
    ...

def sample_robot_target_length(robot_lengths: np.ndarray, *, human_len: int, max_stretch: float, rng: np.random.Generator) -> int:
    ...

def build_passthrough_episode(*, state: np.ndarray, action: np.ndarray, source_type: str) -> dict:
    ...
```

其中最重要的是 `sample_robot_target_length`：

```text
从同任务 robot episode 长度分布里采样一个目标长度，
但不允许 target_length > human_len * max_stretch。
```

这样避免 human 被拉得太长，导致图像重复太严重。

---

## 任务 2：实现 MVM-DTW human 重采样

**目的：** 对 human episode 做时间轴重采样，让它靠近 robot template，但不改 robot。

### Step 1：实现 DTW path

核心函数：

```python
def dtw_step_pattern(method: str):
    from dtw import mvmStepPattern, rabinerJuangStepPattern
    if method == "mvm10":
        return mvmStepPattern(10)
    if method == "mvm20":
        return mvmStepPattern(20)
    if method == "rj5c":
        return rabinerJuangStepPattern(5, "c", False)
    raise ValueError(method)
```

默认先用：

```text
mvm10
```

因为我们之前诊断发现：

```text
mvm10: static chunk = 0
mvm20: static chunk = 0
rj5c:  static chunk = 0，但 zero phase step 比较多
manual/symmetric2: static chunk 很多
```

### Step 2：把 DTW path 转成 source phase

核心函数：

```python
def mapped_source_phase_from_path(query_len: int, path: list[tuple[int, int]], target_len: int) -> np.ndarray:
    ...
```

输出：

```text
每个新 human 时间点，对应原始 human episode 的哪个 phase。
```

再换算成：

```python
source_frame_float = phase * (len(action) - 1)
```

### Step 3：插值 action/state，nearest 取图像

action/state：

```python
interpolate_by_phase(state, phase)
interpolate_by_phase(action, phase)
```

图像：

```python
source_frame_nearest = round(source_frame_float)
```

mask：

```python
alignment.has_real_image_start = 只有第一次使用某张原图时为 True
```

### Step 4：输出 human episode

human episode 处理后应该包含：

```text
observation.state：插值后的 state
action：插值后的 action
observation.images.left/right：nearest 原图
alignment.source_frame_float
alignment.source_frame_nearest
alignment.has_real_image_start
alignment.method = mvm10
```

---

## 任务 3：实现 v2.1 数据集重写

**目的：** 输入一个已有 v2.1 PH2D 数据集，输出一个新的 v2.1 数据集。

输入例子：

```text
/data/ph2d/duzetao/ph2d_20dim_pa_v21
```

输出例子：

```text
/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10
```

### Step 1：读取 episode metadata

需要读取：

```text
meta/info.json
meta/episodes.jsonl
meta/tasks.jsonl
meta/ph2d_episode_sources.json
```

`ph2d_episode_sources.json` 用来判断：

```text
source_type == human 或 robot
```

### Step 2：按任务构建 robot template

对每个 task：

```text
取这个 task 的所有 robot episode
取 robot 长度 median 作为 template_len
每条 robot 轨迹线性 resample 到 template_len
归一化局部 xyz
求平均，得到 robot template
```

注意：这个 robot template 只作为 human 对齐参考，不代表要修改 robot 数据。

### Step 3：处理每个 episode

如果是 robot：

```text
parquet 原样复制
只额外加 alignment metadata
alignment.method = robot_passthrough
alignment.has_real_image_start = True
```

如果是 human：

```text
从同任务 robot 长度分布里采样 target_len
限制 target_len <= human_len * max_stretch
用 mvm10 对齐到 robot template
action/state 插值
image nearest
写出新 parquet
```

### Step 4：更新 meta

至少更新：

```text
meta/episodes.jsonl 里的 length
meta/info.json 里的 total_frames
meta/ph2d_episode_sources.json 里的 num_frames / alignment_method
```

后续如果训练需要严格 stats，再重新计算：

```text
meta/episodes_stats.jsonl
meta/stats.json
```

---

## 任务 4：OpenTau 增加 start-row mask

**目的：** 训练时只从真实图像第一次出现的行作为起始帧采样。

原因：

```text
human 被拉长后，同一张图可能重复多次。
如果重复图像行都能作为训练起点，会制造大量重复视觉样本。
```

我们希望：

```text
重复图像行保留在 episode 里，用于 action chunk 连续索引。
但 sampler 不从这些重复图像行开始采样。
```

### Step 1：DatasetConfig 增加字段

在 `src/opentau/configs/default.py`：

```python
sample_start_mask_key: str | None = None
```

训练 config 里写：

```json
"sample_start_mask_key": "alignment.has_real_image_start"
```

### Step 2：LeRobotDataset 建立 index 映射

在 `LeRobotDataset.__init__` 里：

```python
mask = np.asarray(self.hf_dataset.with_format("numpy")[sample_start_mask_key], dtype=bool)
self.sample_start_indices = np.nonzero(mask)[0]
```

### Step 3：改 `__len__`

```python
def __len__(self):
    if self.sample_start_indices is not None:
        return len(self.sample_start_indices)
    return self.num_frames
```

### Step 4：改 `__getitem__`

在最前面：

```python
if self.sample_start_indices is not None:
    idx = int(self.sample_start_indices[int(idx)])
```

这样 sampler 看到的是“压缩后的有效起点集合”，但内部取 action chunk 时仍然使用真实 row index。

---

## 任务 5：做数据验证脚本

新增：

```text
/data/OpenTau/claude/ph2d/validate_h2r_aligned_dataset.py
```

输出：

```text
/data/ph2d_viz/h2r_mvm10_aligned/episode_alignment_summary.csv
```

每个 episode 统计：

```text
episode_index
source_type
length
unique_source_images
image_repeat_ratio
max_repeat_run
valid_start_count
```

重点看：

```text
human image_repeat_ratio 不要太高
human max_repeat_run 不要太大
valid_start_count 不要太少
robot image_repeat_ratio 应该是 0
```

---

## 任务 6：训练配置

新增训练 config：

```text
/data/OpenTau/configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json
```

关键字段：

```json
"root": "/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10",
"sample_start_mask_key": "alignment.has_real_image_start"
```

保留：

```json
"image_resample_strategy": "nearest",
"vector_resample_strategy": "linear"
```

训练命令示例：

```bash
cd /data/OpenTau

CUDA_VISIBLE_DEVICES=0,1 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --config_path configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json
```

---

## 任务 7：端到端 smoke test

### Step 1：先生成一个 smoke 版本

```bash
cd /data/OpenTau

/data/OpenTau/.venv/bin/python claude/ph2d/build_human_to_robot_aligned_v21.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21 \
  --output-root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_smoke \
  --hand right \
  --method mvm10 \
  --window-size 20 \
  --max-stretch 2.5 \
  --seed 0 \
  --overwrite
```

### Step 2：检查一条 human parquet

```bash
cd /data/OpenTau

/data/OpenTau/.venv/bin/python - <<'PY'
import pandas as pd
from pathlib import Path

root = Path('/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_smoke')
paths = sorted((root / 'data').glob('**/episode_*.parquet'))

for p in paths:
    df = pd.read_parquet(p)
    if 'alignment.has_real_image_start' in df and not bool(df['alignment.has_real_image_start'].all()):
        print(p)
        print(df[['frame_index','alignment.source_frame_float','alignment.source_frame_nearest','alignment.has_real_image_start']].head(20))
        break
PY
```

应该看到：

```text
同一个 source_frame_nearest 可能重复
但只有第一次重复位置 has_real_image_start=True
```

### Step 3：跑一个很短训练

```bash
cd /data/OpenTau

CUDA_VISIBLE_DEVICES=0,1 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --config_path configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json \
  --steps=20 \
  --save_freq=20 \
  --wandb.mode=offline
```

期望：

```text
训练能跑到 step 20
没有 dataset indexing error
没有 action chunk shape error
```

---

## 最终验收标准

这条数据处理流程完成后，应该满足：

1. **robot 原始数据不变**
   - robot action/state/image 不做 DTW。
   - 只额外增加 alignment metadata。

2. **human 长度分布靠近 robot**
   - human target length 从同任务 robot 长度分布里采样。
   - 不再全部固定成 248。

3. **图像不插值**
   - human 图像只用 nearest 原始图像。
   - 记录重复率。

4. **训练起点只来自真实图像第一次使用的位置**
   - `alignment.has_real_image_start=True` 才能被 sampler 采样为 start。

5. **action chunk 连续**
   - 虽然训练起点被 mask 限制，但 action chunk 仍然从完整 episode 中连续取。

6. **能跑 smoke training**
   - 至少 `steps=20` 能跑通。

---

## 我推荐的执行顺序

先做：

```text
Task 1 -> Task 2 -> Task 3 -> Task 5
```

也就是先把数据生成和诊断做好。

确认数据看起来合理后，再做：

```text
Task 4 -> Task 6 -> Task 7
```

也就是再改 OpenTau sampler 并训练。

这样风险最小：如果数据处理出来本身不合理，就先不用碰训练代码。
