# PH2D Embedding Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a minimal optional embedding alignment loss to PI05 that pulls human and robot representations together for the same response label, while keeping the existing training path intact.

**Architecture:** Extend `PI05Config` with an optional alignment weight and pooling mode, then compute a small auxiliary loss from the VLM last-layer prefix embeddings inside `PI05.forward()`. The loss will group samples by response text and source label, average pool the prefix tokens, and penalize cross-source distance only when both sources appear for the same response in the batch. Train/eval logging will treat the new loss as a first-class metric without changing the existing MSE/CE behavior for other runs.

**Tech Stack:** Python, PyTorch, OpenTau training loop, Draccus configs, pytest.

---

### Task 1: Add optional alignment loss plumbing to PI05

**Files:**
- Modify: `src/opentau/policies/pi05/configuration_pi05.py`
- Modify: `src/opentau/policies/pi05/modeling_pi05.py`

- [ ] **Step 1: Add a failing unit test for the new config fields and helper behavior**

```python
def test_embedding_alignment_weight_defaults_to_zero():
    cfg = PI05Config()
    assert cfg.embedding_alignment_weight == 0.0
```

- [ ] **Step 2: Run the test and confirm it fails before implementation**

Run: `pytest tests/policies/test_pi05_loss_weights.py -q`
Expected: failure because `embedding_alignment_weight` does not exist yet.

- [ ] **Step 3: Implement the config field and a minimal alignment helper**

```python
embedding_alignment_weight: float = 0.0
embedding_alignment_pool_mode: str = "all_prefix"
embedding_alignment_same_response_only: bool = True
```

```python
def _compute_embedding_alignment_loss(prefix_out, prefix_pad_masks, batch, config):
    # mean-pool prefix tokens, infer human vs robot from batch metadata,
    # group by response text, and return a scalar loss.
    ...
```

- [ ] **Step 4: Run the policy tests and confirm the new helper passes**

Run: `pytest tests/policies/test_pi05_loss_weights.py -q`
Expected: PASS.

### Task 2: Thread the new loss through training and logging

**Files:**
- Modify: `src/opentau/scripts/train.py`
- Modify: `src/opentau/scripts/profile_step.py`
- Modify: `src/opentau/scripts/find_unused_params.py`

- [ ] **Step 1: Add a failing test for weighted aggregation of arbitrary loss keys**

```python
def test_update_policy_includes_align_loss():
    losses = {"MSE": torch.tensor(1.0), "CE": torch.tensor(2.0), "ALIGN": torch.tensor(0.5)}
    ...
```

- [ ] **Step 2: Run the test and confirm the current training loop ignores `ALIGN`**

Run: `pytest tests/scripts/test_train.py -q`
Expected: failure or missing metric handling.

- [ ] **Step 3: Update the training loop to sum any present loss keys using `cfg.loss_weighting`**

```python
total_loss = sum(cfg.loss_weighting.get(name, 0.0) * value for name, value in losses.items())
```

- [ ] **Step 4: Add `ALIGN` to train/val meters and logs**

```python
"align_loss": AverageMeter("align_loss", ":.3f")
```

```python
accelerator.log({"Training/ALIGN Loss": log_dict["align_loss"]}, step=step)
```

- [ ] **Step 5: Run the train-script tests**

Run: `pytest tests/scripts/test_train.py -q`
Expected: PASS.

### Task 3: Add a dedicated ablation config and verify it parses

**Files:**
- Add: `configs/ph2d/train_ph2d_pick_cube_manual_subtask_20ep_response_align_pi05.json`
- Optional: `claude/ph2d/write_manual_subtask_probe_config.py`

- [ ] **Step 1: Create a config derived from the current response-only probe**

```json
{
  "loss_weighting": {"MSE": 0, "CE": 1, "ALIGN": 0.05},
  "policy": {
    "fast_action_ce_weight": 0.0,
    "include_discrete_actions_in_prefix": false,
    "embedding_alignment_weight": 0.05
  }
}
```

- [ ] **Step 2: Run the config parser against the new file**

Run: `python - <<'PY' ... parse(config_class=TrainPipelineConfig, config_path=...) ... PY`

Expected: config loads and validates with the new knobs present.

- [ ] **Step 3: Run a tiny smoke test of the forward path**

Run: one batch through `PI05.forward()` with synthetic metadata fields for `response` and `robot_type`.

Expected: returns `{"MSE", "CE", "ALIGN"}` with a non-negative scalar ALIGN loss when both sources are present.

