# PH2D DCT Frequency Analysis V1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand the PH2D DCT action-frequency diagnostic into a fuller evidence package for low-frequency shared human/robot motion and high-frequency embodiment-specific detail.

**Architecture:** Extend `claude/ph2d/analyze_dct_action_frequency.py` with richer frequency bands, pairing baselines, group/task summaries, reconstruction curves, retrieval metrics, and additional plots. Keep the script offline-only and leave training code untouched.

**Tech Stack:** Python, NumPy, pandas, SciPy DCT, matplotlib, OpenTau LeRobot helpers, pytest.

---

### Task 1: Add Tests for V1 Frequency Utilities

**Files:**
- Modify: `tests/scripts/test_dct_action_frequency.py`
- Modify: `claude/ph2d/analyze_dct_action_frequency.py`

- [ ] **Step 1: Add tests**

Add tests for:

- `_extended_band_slices(50)` returning `dc`, `low_ac`, `dc_low`, `mid`, `high`.
- `_prefix_reconstruction_errors(chunks, coeffs, [1, 2, 4])` producing monotonic non-increasing errors.
- `_group_feature_matrix(coeffs, band_slice, group_slice)` returning expected flattened shape.

- [ ] **Step 2: Run failing tests**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/scripts/test_dct_action_frequency.py
```

Expected: FAIL because the new helper functions do not exist.

### Task 2: Implement V1 Metrics

**Files:**
- Modify: `claude/ph2d/analyze_dct_action_frequency.py`

- [ ] **Step 1: Add extended band helper**

Bands:

```text
dc: 0
low_ac: 1..5
dc_low: 0..5
mid: 6..15
high: 16..49
```

- [ ] **Step 2: Add group-level feature extraction**

Use groups:

```text
left_xyz, left_rot6d, left_gripper,
right_xyz, right_rot6d, right_gripper
```

- [ ] **Step 3: Add pairing baselines**

For each representation and band, compute:

```text
same_response_nearest
same_response_random
any_response_nearest
target_episode_nearest
```

- [ ] **Step 4: Add task summaries**

Write table:

```text
tables/task_band_similarity.csv
```

- [ ] **Step 5: Add group summaries**

Write table:

```text
tables/group_band_similarity.csv
```

- [ ] **Step 6: Add reconstruction error curves**

For `K = 1,2,4,8,16,32,50`, write:

```text
tables/reconstruction_error.csv
plots/reconstruction_error_curve_ee_delta.png
```

- [ ] **Step 7: Add retrieval summary**

Use band features to retrieve nearest robot chunks and report same-response ratio:

```text
tables/retrieval_by_band.csv
plots/retrieval_same_response_by_band_ee_delta.png
```

### Task 3: Add V1 Visualizations

**Files:**
- Modify: `claude/ph2d/analyze_dct_action_frequency.py`

- [ ] **Step 1: Group similarity plot**

Write:

```text
plots/band_similarity_by_group_ee_delta.png
```

- [ ] **Step 2: Top task plot**

Write:

```text
plots/band_similarity_by_task_top20_ee_delta.png
```

- [ ] **Step 3: Retrieval plot**

Write:

```text
plots/retrieval_same_response_by_band_ee_delta.png
```

- [ ] **Step 4: Existing plots remain**

Keep all v0 plot outputs unchanged.

### Task 4: Run V1 Experiment

**Files:**
- Outputs under: `/data/prework/experiments/ph2d_dct_frequency_analysis_v1/fullish`

- [ ] **Step 1: Run tests**

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/scripts/test_dct_action_frequency.py
```

Expected: PASS.

- [ ] **Step 2: Run analysis**

```bash
/data/OpenTau/.venv/bin/python claude/ph2d/analyze_dct_action_frequency.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --output-dir /data/prework/experiments/ph2d_dct_frequency_analysis_v1/fullish \
  --representation both \
  --chunk-size 50 \
  --max-episodes-per-source 96 \
  --max-starts-per-episode 32 \
  --sample-start-mask-key alignment.has_real_image_start \
  --seed 0
```

Expected: command succeeds and writes all v1 tables/plots.

### Task 5: Summarize Findings

**Files:**
- Verify: `/data/prework/experiments/ph2d_dct_frequency_analysis_v1/fullish/summary.md`

- [ ] **Step 1: Inspect key metrics**

Check:

- low_ac / dc_low vs high normalized L2 and cosine.
- same_response_nearest vs same_response_random.
- group-level right_xyz/right_gripper/right_rot6d patterns.
- task-level tasks with strongest/weakest low-frequency alignment.

- [ ] **Step 2: Report concise findings**

Final user response should say:

- where the v1 result is,
- which plots to inspect first,
- whether low-frequency similarity survives baselines,
- what this implies for visual/action adapter design.
