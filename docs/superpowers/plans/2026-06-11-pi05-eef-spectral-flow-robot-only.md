# PI05 EEF Spectral Flow Robot-Only Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the minimum robot-only validation path for PI05 with GR1 EEF actions, then add frequency-domain and two-stage spectral flow matching only after the EEF baseline is proven stable.

**Architecture:** Keep the data path conservative: LeRobot absolute EEF20 -> existing PI05 `ee_delta` conversion -> existing action normalization -> flow matching. The first spectral version transforms the normalized action chunk with DCT inside PI05, predicts flow in DCT coefficient space, and converts generated coefficients back with IDCT before the existing unnormalization and `ee_delta` inversion. Two-stage spectral flow is added as a schedule on top of that same DCT path, not as a new architecture at first.

**Tech Stack:** OpenTau PI05, PyTorch, LeRobot v2.1 metadata, existing GR1 EEF20 datasets under `/data/robocasa_data/eef20`, existing `prepare_delta_action_stats.py`, existing PI05 training launcher `opentau-train`.

---

## Why This Order

Do not start with human+robot. The first hard question is whether GR1 robot data in EEF/`ee_delta` form can train and evaluate under ordinary PI05 flow matching. If that fails, spectral flow and human data will only add ambiguity.

The intended gates are:

1. **Gate A: GR1 EEF data is valid.** Dataloader normalization produces normalized action `mean_sq` around order 1, not tens or hundreds.
2. **Gate B: Original PI05 can learn GR1 EEF/`ee_delta`.** Robot-only training has stable MSE, stable grad norm, checkpoint reload works, and offline action samples are finite.
3. **Gate C: DCT flow is not worse than time-domain flow.** Frequency-domain PI05 trains without NaNs and reconstructs action chunks after IDCT.
4. **Gate D: Two-stage spectral flow is viable.** Hard/smooth low-high schedules do not collapse on robot-only training.

Only after these gates should EgoDex/PH2D human data enter the project.

## Existing Code Facts

PI05 already supports EEF deltas:

- `src/opentau/policies/pi05/configuration_pi05.py`
  - `action_representation` supports `"absolute"`, `"delta"`, `"ee_delta"`.
  - `action_delta_pose_slices` supports 9D `xyz + rot6d` pose slices.

- `src/opentau/policies/pi05/modeling_pi05.py`
  - `_apply_action_representation()` converts absolute actions before normalization.
  - `_invert_action_representation()` converts generated deltas back to absolute actions after unnormalization.
  - Training currently does flow matching on normalized actions:

```python
x_t = time_expanded * noise + (1 - time_expanded) * actions
u_t = noise - actions
mse_loss = F.mse_loss(u_t, v_t, reduction="none")
```

The first spectral implementation should wrap this normalized `actions` tensor, not raw absolute actions.

## Data Assumptions

Current local GR1 EEF20 smoke data exists:

```text
/data/robocasa_data/eef20/gr1_unified.PnPBottleToCabinetClose_first20_cam_egoview
```

It has:

```text
observation.state: 20D EEF
action: 20D EEF
observation.images.ego_view: video, 256x256
response: string
source: string
```

The 20D order is:

```text
left_x,left_y,left_z,left_rot6d_0..5,left_gripper,
right_x,right_y,right_z,right_rot6d_0..5,right_gripper
```

Use pose slices:

```json
[[0, 9], [10, 19]]
```

---

### Task 1: Prepare GR1 EEF Delta Stats Root

**Files:**
- Read: `/data/robocasa_data/eef20/gr1_unified.PnPBottleToCabinetClose_first20_cam_egoview`
- Create: `/data/robocasa_data/eef20/gr1_unified.PnPBottleToCabinetClose_first20_cam_egoview_ee_delta_action_stats`

- [ ] **Step 1: Generate `ee_delta` stats for the first 20 GR1 episodes**

Run:

```bash
cd /data/OpenTau

/data/OpenTau/.venv/bin/python src/opentau/scripts/prepare_delta_action_stats.py \
  --root /data/robocasa_data/eef20/gr1_unified.PnPBottleToCabinetClose_first20_cam_egoview \
  --copy-to /data/robocasa_data/eef20/gr1_unified.PnPBottleToCabinetClose_first20_cam_egoview_ee_delta_action_stats \
  --delta-mode ee_delta \
  --pose-slices "0:9,10:19" \
  --chunk-size 50 \
  --overwrite
```

Expected:

```text
meta/info.json exists in the copied root.
meta/episodes_stats.jsonl exists.
meta/stats.json exists.
No NaN or missing action/state errors.
```

- [ ] **Step 2: Inspect feature metadata**

Run:

```bash
/data/OpenTau/.venv/bin/python - <<'PY'
import json
from pathlib import Path

root = Path("/data/robocasa_data/eef20/gr1_unified.PnPBottleToCabinetClose_first20_cam_egoview_ee_delta_action_stats")
info = json.loads((root / "meta/info.json").read_text())
print("total_episodes", info.get("total_episodes"))
for key, value in info["features"].items():
    print(key, value.get("shape"), value.get("dtype") or value.get("type"))
PY
```

Expected:

```text
total_episodes 20
observation.state [20] float32
action [20] float32
observation.images.ego_view [256, 256, 3] video
```

---

### Task 2: Create GR1 Robot-Only PI05 EEF Config

**Files:**
- Create: `configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json`

- [ ] **Step 1: Create config directory**

Run:

```bash
mkdir -p /data/OpenTau/configs/robocasa
```

- [ ] **Step 2: Add the robot-only config**

Create `configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json` with:

```json
{
  "dataset_mixture": {
    "datasets": [
      {
        "repo_id": "duzetao/gr1_pnp_bottle_to_cabinet_eef20_first20",
        "root": "/data/robocasa_data/eef20/gr1_unified.PnPBottleToCabinetClose_first20_cam_egoview_ee_delta_action_stats",
        "episodes": [
          0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
          10, 11, 12, 13, 14, 15, 16, 17, 18, 19
        ],
        "data_features_name_mapping": {
          "camera0": "observation.images.ego_view",
          "state": "observation.state",
          "actions": "action",
          "prompt": "task",
          "response": "response"
        },
        "val_split_ratio": 0.05
      }
    ],
    "weights": [1.0],
    "action_freq": 20.0,
    "image_resample_strategy": "nearest",
    "vector_resample_strategy": "nearest"
  },
  "policy": {
    "type": "pi05",
    "pretrained_path": "/data/TensorAuto_pi05_base",
    "n_obs_steps": 1,
    "normalization_mapping": {
      "VISUAL": "IDENTITY",
      "STATE": "MIN_MAX",
      "ACTION": "MEAN_STD"
    },
    "chunk_size": 50,
    "predict_response": true,
    "n_action_steps": 50,
    "max_state_dim": 32,
    "max_action_dim": 32,
    "proj_width": 1024,
    "num_steps": 10,
    "attention_implementation": "eager",
    "freeze_vision_encoder": true,
    "train_expert_only": true,
    "prompt_max_length": 256,
    "discrete_action_max_length": 128,
    "max_delay": 0,
    "optimizer_lr": 2.5e-5,
    "optimizer_betas": [0.9, 0.95],
    "optimizer_eps": 1e-8,
    "optimizer_weight_decay": 1e-10,
    "scheduler_warmup_steps": 100,
    "scheduler_decay_steps": 1000,
    "scheduler_decay_lr": 2.5e-6,
    "fast_action_ce_weight": 1.0,
    "action_representation": "ee_delta",
    "action_delta_pose_slices": [[0, 9], [10, 19]]
  },
  "resume": false,
  "seed": 1000,
  "resolution": [224, 224],
  "num_cams": 1,
  "max_state_dim": 32,
  "max_action_dim": 32,
  "action_chunk": 50,
  "loss_weighting": {"MSE": 1, "CE": 1},
  "num_workers": 4,
  "batch_size": 2,
  "gradient_accumulation_steps": 1,
  "dataloader_batch_size": 2,
  "prefetch_factor": 4,
  "steps": 1000,
  "log_freq": 20,
  "save_checkpoint": true,
  "save_freq": 500,
  "val_freq": 0,
  "use_policy_training_preset": false,
  "trace_nans": false,
  "optimizer": {
    "type": "adamw",
    "lr": 2.5e-5,
    "weight_decay": 1e-10,
    "grad_clip_norm": 10.0,
    "betas": [0.9, 0.95],
    "eps": 1e-8
  },
  "scheduler": {
    "type": "cosine_decay_with_warmup",
    "num_warmup_steps": 100,
    "num_decay_steps": 1000,
    "peak_lr": 2.5e-5,
    "decay_lr": 2.5e-6
  },
  "wandb": {
    "enable": false,
    "project": "pi05_gr1_eef20",
    "name": "gr1_eef20_first20_ee_delta_baseline",
    "notes": "Robot-only GR1 EEF20 ee_delta PI05 smoke",
    "tags": ["gr1", "eef20", "ee_delta", "robot_only"],
    "disable_artifact": true
  }
}
```

- [ ] **Step 3: Validate JSON**

Run:

```bash
/data/OpenTau/.venv/bin/python -m json.tool \
  configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json \
  >/tmp/gr1_eef20_config.json
```

Expected:

```text
Command exits 0.
```

---

### Task 3: Verify Dataloader Action Normalization

**Files:**
- Read: `claude/ph2d/diagnose_dataloader_action_normalization.py`
- Read: `configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json`

- [ ] **Step 1: Run the existing PI05 dataloader diagnostic**

Run:

```bash
CUDA_VISIBLE_DEVICES= /data/OpenTau/.venv/bin/python \
  claude/ph2d/diagnose_dataloader_action_normalization.py \
  --config configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json \
  --samples-per-dataset 8
```

Expected:

```text
action_representation=ee_delta
action_delta_pose_slices=[[0, 9], [10, 19]]
raw absolute actions shape=(8, 50, 32)
converted actions shape=(8, 50, 32)
normalized actions real timesteps mean_sq should be order 0.5 to 2.
```

If `mean_sq` is much larger than 5:

```text
Do not train yet.
Check that the config root points to the ee_delta stats root.
Check that pose slices are exactly [[0,9],[10,19]].
Check that state/action both use the same EEF20 coordinate convention.
```

---

### Task 4: Train Original PI05 on GR1 EEF20 Robot-Only

**Files:**
- Read: `configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json`
- Output: `outputs/train/.../checkpoints/*`

- [ ] **Step 1: Run a 1k-step EEF baseline**

Use one GPU first:

```bash
cd /data/OpenTau

CUDA_VISIBLE_DEVICES=0 OPENTAU_DEBUG_PI05_ACTION_STATS=1 opentau-train \
  --policy.path=/data/TensorAuto_pi05_base \
  --config_path configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json
```

Expected early debug:

```text
policy.normalized_actions std near order 1
model.noise std near 1
model.u_t_target std not huge
model.v_t_prediction finite
```

Expected training:

```text
mse_loss does not explode.
grad_norm does not stay extremely large.
checkpoints/000500 and checkpoints/001000 are created.
```

- [ ] **Step 2: If stable, scale to more robot data**

Create a second config only after the first20 smoke passes:

```text
configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_full_robot.json
```

Use the full GR1 EEF20 stats root when available. Keep all method fields the same. Only change dataset root, episodes, and training steps.

---

### Task 5: Add DCT/IDCT Action Helpers

**Files:**
- Create: `src/opentau/policies/pi05/spectral_actions.py`
- Test: `tests/policies/pi05/test_spectral_actions.py`

- [ ] **Step 1: Write tests for DCT round-trip and block masks**

Create `tests/policies/pi05/test_spectral_actions.py`:

```python
import torch

from opentau.policies.pi05.spectral_actions import (
    build_dct_matrix,
    dct_time,
    frequency_block_mask,
    idct_time,
)


def test_dct_time_roundtrip():
    torch.manual_seed(0)
    actions = torch.randn(3, 50, 32)
    coeffs = dct_time(actions)
    restored = idct_time(coeffs)
    torch.testing.assert_close(restored, actions, rtol=1e-5, atol=1e-5)


def test_dct_matrix_is_orthonormal():
    matrix = build_dct_matrix(50, device=torch.device("cpu"), dtype=torch.float32)
    eye = matrix @ matrix.T
    torch.testing.assert_close(eye, torch.eye(50), rtol=1e-5, atol=1e-5)


def test_frequency_block_mask_low_high_split():
    low = frequency_block_mask(50, 32, low_dim=12, block="low", device=torch.device("cpu"))
    high = frequency_block_mask(50, 32, low_dim=12, block="high", device=torch.device("cpu"))
    assert low.shape == (1, 50, 32)
    assert high.shape == (1, 50, 32)
    assert bool(low[:, :12].all())
    assert not bool(low[:, 12:].any())
    assert not bool(high[:, :12].any())
    assert bool(high[:, 12:].all())
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/policies/pi05/test_spectral_actions.py
```

Expected:

```text
ModuleNotFoundError: No module named 'opentau.policies.pi05.spectral_actions'
```

- [ ] **Step 3: Implement helper module**

Create `src/opentau/policies/pi05/spectral_actions.py`:

```python
from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=32)
def _cached_dct_matrix(length: int, device_type: str, dtype_name: str) -> Tensor:
    dtype = getattr(torch, dtype_name)
    device = torch.device(device_type)
    n = torch.arange(length, device=device, dtype=dtype)
    k = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    matrix = torch.cos(math.pi / length * (n + 0.5) * k)
    matrix[0] *= math.sqrt(1.0 / length)
    matrix[1:] *= math.sqrt(2.0 / length)
    return matrix


def build_dct_matrix(length: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    dtype_name = str(dtype).removeprefix("torch.")
    matrix = _cached_dct_matrix(length, device.type, dtype_name)
    if matrix.device != device:
        matrix = matrix.to(device=device)
    return matrix


def dct_time(actions: Tensor) -> Tensor:
    if actions.ndim != 3:
        raise ValueError(f"actions must have shape (B, T, D), got {tuple(actions.shape)}")
    matrix = build_dct_matrix(actions.shape[1], device=actions.device, dtype=actions.dtype)
    return torch.einsum("kt,btd->bkd", matrix, actions)


def idct_time(coeffs: Tensor) -> Tensor:
    if coeffs.ndim != 3:
        raise ValueError(f"coeffs must have shape (B, T, D), got {tuple(coeffs.shape)}")
    matrix = build_dct_matrix(coeffs.shape[1], device=coeffs.device, dtype=coeffs.dtype)
    return torch.einsum("tk,bkd->btd", matrix.T, coeffs)


def frequency_block_mask(
    chunk_size: int,
    action_dim: int,
    *,
    low_dim: int,
    block: str,
    device: torch.device,
    dtype: torch.dtype = torch.bool,
) -> Tensor:
    if not 0 < low_dim < chunk_size:
        raise ValueError(f"low_dim must be in (0, {chunk_size}), got {low_dim}")
    mask = torch.zeros((1, chunk_size, action_dim), device=device, dtype=torch.bool)
    if block == "low":
        mask[:, :low_dim, :] = True
    elif block == "high":
        mask[:, low_dim:, :] = True
    else:
        raise ValueError(f"block must be 'low' or 'high', got {block!r}")
    return mask.to(dtype=dtype)
```

- [ ] **Step 4: Run tests and verify pass**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/policies/pi05/test_spectral_actions.py
```

Expected:

```text
3 passed
```

---

### Task 6: Add PI05 Config Switches for Spectral Flow

**Files:**
- Modify: `src/opentau/policies/pi05/configuration_pi05.py`
- Test: `tests/policies/pi05/test_pi05_spectral_config.py`

- [ ] **Step 1: Add config tests**

Create `tests/policies/pi05/test_pi05_spectral_config.py`:

```python
import pytest

from opentau.policies.pi05.configuration_pi05 import PI05Config


def test_default_action_flow_space_is_time():
    cfg = PI05Config()
    assert cfg.action_flow_space == "time"
    assert cfg.action_flow_schedule == "linear"


def test_dct_low_dim_must_fit_chunk():
    with pytest.raises(ValueError, match="action_dct_low_dim"):
        PI05Config(action_flow_space="dct", chunk_size=50, action_dct_low_dim=50)


def test_piecewise_schedule_requires_dct_space():
    with pytest.raises(ValueError, match="requires action_flow_space='dct'"):
        PI05Config(action_flow_space="time", action_flow_schedule="hard_piecewise")
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/policies/pi05/test_pi05_spectral_config.py
```

Expected:

```text
AttributeError or failed assertions because fields do not exist yet.
```

- [ ] **Step 3: Add config fields**

Modify `src/opentau/policies/pi05/configuration_pi05.py`:

Add to imports:

```python
from typing import Literal
```

The import already exists, so do not duplicate it.

Add dataclass fields near `num_steps`:

```python
    # Action flow parameterization.
    # "time" preserves the original PI05 behavior.
    # "dct" runs flow matching in DCT coefficient space along the action chunk axis.
    action_flow_space: Literal["time", "dct"] = "time"
    action_flow_schedule: Literal["linear", "hard_piecewise", "smooth_piecewise"] = "linear"
    action_dct_low_dim: int = 12
    action_spectral_mask_inference: bool = True
```

Add validation in `__post_init__`:

```python
        if self.action_flow_space not in ("time", "dct"):
            raise ValueError(f"action_flow_space must be 'time' or 'dct', got {self.action_flow_space!r}")
        if self.action_flow_schedule not in ("linear", "hard_piecewise", "smooth_piecewise"):
            raise ValueError(
                "action_flow_schedule must be 'linear', 'hard_piecewise', or 'smooth_piecewise', "
                f"got {self.action_flow_schedule!r}"
            )
        if self.action_flow_schedule != "linear" and self.action_flow_space != "dct":
            raise ValueError(
                f"action_flow_schedule={self.action_flow_schedule!r} requires action_flow_space='dct'"
            )
        if not 0 < self.action_dct_low_dim < self.chunk_size:
            raise ValueError(
                f"action_dct_low_dim must be in (0, chunk_size={self.chunk_size}), "
                f"got {self.action_dct_low_dim}"
            )
```

- [ ] **Step 4: Run config tests**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/policies/pi05/test_pi05_spectral_config.py
```

Expected:

```text
3 passed
```

---

### Task 7: Implement DCT Flow in PI05 Training and Sampling

**Files:**
- Modify: `src/opentau/policies/pi05/modeling_pi05.py`
- Test: `tests/policies/pi05/test_spectral_flow_paths.py`

- [ ] **Step 1: Add pure path tests**

Create `tests/policies/pi05/test_spectral_flow_paths.py`:

```python
import torch

from opentau.policies.pi05.modeling_pi05 import _prepare_action_flow_target, _recover_action_flow_sample
from opentau.policies.pi05.configuration_pi05 import PI05Config


def test_time_flow_target_preserves_actions():
    cfg = PI05Config(action_flow_space="time")
    actions = torch.randn(2, 50, 32)
    target = _prepare_action_flow_target(cfg, actions)
    torch.testing.assert_close(target, actions)
    recovered = _recover_action_flow_sample(cfg, target)
    torch.testing.assert_close(recovered, actions)


def test_dct_flow_target_roundtrip():
    cfg = PI05Config(action_flow_space="dct", chunk_size=50, n_action_steps=50, action_dct_low_dim=12)
    actions = torch.randn(2, 50, 32)
    target = _prepare_action_flow_target(cfg, actions)
    assert target.shape == actions.shape
    recovered = _recover_action_flow_sample(cfg, target)
    torch.testing.assert_close(recovered, actions, rtol=1e-5, atol=1e-5)
```

- [ ] **Step 2: Run tests and verify fail**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/policies/pi05/test_spectral_flow_paths.py
```

Expected:

```text
ImportError because helper functions do not exist yet.
```

- [ ] **Step 3: Add imports and helper functions to `modeling_pi05.py`**

Add import:

```python
from opentau.policies.pi05.spectral_actions import dct_time, frequency_block_mask, idct_time
```

Add helpers near `_apply_action_representation()`:

```python
def _prepare_action_flow_target(config: PI05Config, actions: Tensor) -> Tensor:
    if getattr(config, "action_flow_space", "time") == "time":
        return actions
    if config.action_flow_space == "dct":
        return dct_time(actions)
    raise ValueError(f"Unsupported action_flow_space: {config.action_flow_space!r}")


def _recover_action_flow_sample(config: PI05Config, sample: Tensor) -> Tensor:
    if getattr(config, "action_flow_space", "time") == "time":
        return sample
    if config.action_flow_space == "dct":
        return idct_time(sample)
    raise ValueError(f"Unsupported action_flow_space: {config.action_flow_space!r}")
```

- [ ] **Step 4: Use DCT target in training**

In `PI05FlowMatching.forward()`, replace:

```python
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
```

with:

```python
        flow_target = _prepare_action_flow_target(self.config, actions)

        if noise is None:
            noise = self.sample_noise(flow_target.shape, flow_target.device)
```

Then replace:

```python
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
```

with:

```python
        x_t = time_expanded * noise + (1 - time_expanded) * flow_target
        u_t = noise - flow_target
```

For debug, keep printing `model.normalized_actions` as the time-domain normalized actions, and add:

```python
            _debug_tensor_stats("model.flow_target", flow_target)
```

- [ ] **Step 5: Recover IDCT at sampling return**

In `PI05FlowMatching.sample_actions()`, replace the final:

```python
        return x_t
```

with:

```python
        return _recover_action_flow_sample(self.config, x_t)
```

This keeps the outer policy wrapper unchanged: it still receives normalized time-domain action chunks, unnormalizes them, and inverts `ee_delta`.

- [ ] **Step 6: Run path and DCT tests**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q \
  tests/policies/pi05/test_spectral_actions.py \
  tests/policies/pi05/test_spectral_flow_paths.py \
  tests/policies/pi05/test_pi05_spectral_config.py
```

Expected:

```text
All tests pass.
```

---

### Task 8: Create DCT Robot-Only Config and Train

**Files:**
- Create: `configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct.json`

- [ ] **Step 1: Copy baseline config**

Run:

```bash
cp configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20.json \
   configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct.json
```

- [ ] **Step 2: Add DCT fields**

Edit the copied config under `"policy"`:

```json
    "action_flow_space": "dct",
    "action_flow_schedule": "linear",
    "action_dct_low_dim": 12,
    "action_spectral_mask_inference": true
```

Set `"wandb.name"` to:

```json
"gr1_eef20_first20_ee_delta_dct_flow"
```

- [ ] **Step 3: Run dataloader diagnostic**

Run the same normalization diagnostic:

```bash
CUDA_VISIBLE_DEVICES= /data/OpenTau/.venv/bin/python \
  claude/ph2d/diagnose_dataloader_action_normalization.py \
  --config configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct.json \
  --samples-per-dataset 8
```

Expected:

```text
Same action normalization as baseline. DCT does not change dataloader stats.
```

- [ ] **Step 4: Train DCT linear flow**

Run:

```bash
cd /data/OpenTau

CUDA_VISIBLE_DEVICES=0 OPENTAU_DEBUG_PI05_ACTION_STATS=1 opentau-train \
  --policy.path=/data/TensorAuto_pi05_base \
  --config_path configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct.json
```

Expected:

```text
model.flow_target finite.
mse_loss stable.
checkpoint saves.
```

Compare against Task 4:

```text
DCT flow should not be obviously worse than time flow on robot-only smoke.
If DCT MSE is higher but rollout/offline actions are finite, continue.
If DCT outputs NaNs or action magnitudes explode, stop before two-stage.
```

---

### Task 9: Add Two-Stage Spectral Flow Schedule

**Files:**
- Modify: `src/opentau/policies/pi05/modeling_pi05.py`
- Test: `tests/policies/pi05/test_spectral_flow_schedule.py`

- [ ] **Step 1: Add schedule tests**

Create `tests/policies/pi05/test_spectral_flow_schedule.py`:

```python
import torch

from opentau.policies.pi05.configuration_pi05 import PI05Config
from opentau.policies.pi05.modeling_pi05 import _spectral_flow_active_mask


def test_linear_schedule_activates_all_dims():
    cfg = PI05Config(action_flow_space="dct", action_flow_schedule="linear", chunk_size=50)
    time = torch.full((2, 50), 0.25)
    mask = _spectral_flow_active_mask(cfg, time, action_dim=32)
    assert mask.shape == (2, 50, 32)
    assert bool(mask.all())


def test_hard_piecewise_uses_low_then_high():
    cfg = PI05Config(
        action_flow_space="dct",
        action_flow_schedule="hard_piecewise",
        chunk_size=50,
        action_dct_low_dim=12,
    )
    time = torch.stack([torch.full((50,), 0.25), torch.full((50,), 0.75)])
    mask = _spectral_flow_active_mask(cfg, time, action_dim=32)
    early = mask[0]
    late = mask[1]
    assert bool(early[:12].all())
    assert not bool(early[12:].any())
    assert not bool(late[:12].any())
    assert bool(late[12:].all())
```

- [ ] **Step 2: Run tests and verify fail**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/policies/pi05/test_spectral_flow_schedule.py
```

Expected:

```text
ImportError because _spectral_flow_active_mask does not exist yet.
```

- [ ] **Step 3: Implement schedule helper**

Add to `modeling_pi05.py`:

```python
def _spectral_flow_active_mask(config: PI05Config, time: Tensor, action_dim: int) -> Tensor:
    schedule = getattr(config, "action_flow_schedule", "linear")
    if time.ndim == 0:
        time = time.reshape(1, 1)
    elif time.ndim == 1:
        time = time[:, None]
    elif time.ndim != 2:
        raise ValueError(f"time must be scalar, 1D, or 2D, got shape {tuple(time.shape)}")

    batch_size = time.shape[0]
    if schedule == "linear" or getattr(config, "action_flow_space", "time") == "time":
        return torch.ones(
            (batch_size, config.chunk_size, action_dim),
            device=time.device,
            dtype=torch.bool,
        )

    low_mask = frequency_block_mask(
        config.chunk_size,
        action_dim,
        low_dim=config.action_dct_low_dim,
        block="low",
        device=time.device,
        dtype=torch.bool,
    )
    high_mask = frequency_block_mask(
        config.chunk_size,
        action_dim,
        low_dim=config.action_dct_low_dim,
        block="high",
        device=time.device,
        dtype=torch.bool,
    )

    if schedule == "hard_piecewise":
        # Diffusion time is normally constant across the chunk when max_delay=0.
        # If a caller passes per-token times, use the first column as the schedule gate.
        use_low = (time[:, :1] < 0.5).reshape(batch_size, 1, 1)
        return torch.where(use_low, low_mask, high_mask)

    if schedule == "smooth_piecewise":
        # First implementation uses the same binary active regions as hard_piecewise.
        # The name is reserved for a later overlapping weight schedule after robot-only smoke passes.
        use_low = (time[:, :1] < 0.5).reshape(batch_size, 1, 1)
        return torch.where(use_low, low_mask, high_mask)

    raise ValueError(f"Unsupported action_flow_schedule: {schedule!r}")
```

- [ ] **Step 4: Apply active mask to training loss**

After:

```python
        mse_loss = F.mse_loss(u_t, v_t, reduction="none")
```

add:

```python
        spectral_mask = _spectral_flow_active_mask(self.config, time, action_dim=mse_loss.shape[-1])
        mse_loss = mse_loss * spectral_mask
```

Do not change `postfix_mask` behavior for time flow. For DCT flow, this keeps the first implementation simple. If many chunks are padded, prefer fixing dataset sampling to avoid padded chunks before adding complicated DCT-aware padding math.

- [ ] **Step 5: Apply active mask during inference**

In `PI05FlowMatching.sample_actions()`, after:

```python
            v_t = self.denoise_step(...)
```

add:

```python
            if getattr(self.config, "action_spectral_mask_inference", True):
                spectral_mask = _spectral_flow_active_mask(self.config, masked_time, action_dim=v_t.shape[-1])
                v_t = v_t * spectral_mask
```

- [ ] **Step 6: Run tests**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q \
  tests/policies/pi05/test_spectral_actions.py \
  tests/policies/pi05/test_spectral_flow_paths.py \
  tests/policies/pi05/test_spectral_flow_schedule.py \
  tests/policies/pi05/test_pi05_spectral_config.py
```

Expected:

```text
All tests pass.
```

---

### Task 10: Train Two-Stage Robot-Only Spectral Variants

**Files:**
- Create: `configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct_hard.json`
- Create: `configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct_smooth.json`

- [ ] **Step 1: Create hard-piecewise config**

Run:

```bash
cp configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct.json \
   configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct_hard.json
```

Set:

```json
"action_flow_schedule": "hard_piecewise"
```

Set `"wandb.name"` to:

```json
"gr1_eef20_first20_ee_delta_dct_hard_piecewise"
```

- [ ] **Step 2: Train hard-piecewise**

Run:

```bash
CUDA_VISIBLE_DEVICES=0 OPENTAU_DEBUG_PI05_ACTION_STATS=1 opentau-train \
  --policy.path=/data/TensorAuto_pi05_base \
  --config_path configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct_hard.json
```

Expected:

```text
No NaNs.
mse_loss decreases or remains stable.
Generated action chunks are finite.
```

- [ ] **Step 3: Create smooth-piecewise config**

Run:

```bash
cp configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct.json \
   configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct_smooth.json
```

Set:

```json
"action_flow_schedule": "smooth_piecewise"
```

Set `"wandb.name"` to:

```json
"gr1_eef20_first20_ee_delta_dct_smooth_piecewise"
```

- [ ] **Step 4: Train smooth-piecewise**

Run:

```bash
CUDA_VISIBLE_DEVICES=0 OPENTAU_DEBUG_PI05_ACTION_STATS=1 opentau-train \
  --policy.path=/data/TensorAuto_pi05_base \
  --config_path configs/robocasa/train_gr1_pnp_bottle_to_cabinet_eef20_ee_delta_pi05_first20_dct_smooth.json
```

Expected:

```text
No NaNs.
Comparable or better stability than hard-piecewise.
```

---

## Evaluation Checklist

For every run, record:

```text
config path
checkpoint path
normalized action debug stats
mse_loss at step 100 / 500 / 1000
grad_norm at step 100 / 500 / 1000
whether checkpoint reload works
offline generated action finite ratio
offline generated action min/max
```

Minimum success:

```text
time-domain EEF baseline works.
DCT linear flow does not collapse.
at least one two-stage schedule trains without NaNs and outputs finite action chunks.
```

Failure interpretation:

```text
If EEF baseline fails, fix data/stats/rollout first.
If EEF baseline works but DCT linear fails, the frequency parameterization is the issue.
If DCT linear works but two-stage fails, the schedule is the issue, not EEF.
If all robot-only variants work, then human+robot spectral filtering becomes worth testing.
```

## Notes on `action_is_pad`

The original PI05 loss masks padded timesteps using `action_is_pad`. After DCT, coefficients mix information across the whole chunk, so a per-timestep padding mask is no longer mathematically clean.

For the first robot-only experiment:

```text
Prefer chunks with no padding.
Keep `max_delay=0`.
Inspect `action_is_pad true_ratio` from the diagnostic.
If padding is frequent, adjust sampling to avoid starts near episode ends before interpreting DCT results.
```

Do not add complicated DCT-aware padding until the simple no-pad or low-pad smoke passes.
