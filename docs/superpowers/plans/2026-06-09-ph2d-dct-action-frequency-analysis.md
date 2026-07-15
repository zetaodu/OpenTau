# PH2D DCT Action Frequency Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline diagnostic that compares PH2D human and robot EEF action chunks in the DCT frequency domain.

**Architecture:** Add one focused analysis script under `claude/ph2d/` plus a small unit test file. The script samples aligned PH2D human/robot chunks, computes absolute and `ee_delta` DCT coefficients along the time axis, summarizes low/mid/high frequency similarity, and writes tables plus visualizations for manual inspection.

**Tech Stack:** Python, NumPy, pandas, matplotlib, scikit-learn if available, OpenTau PH2D helpers, pytest.

---

### Task 1: Add DCT Utilities Tests

**Files:**
- Create: `tests/claude/ph2d/test_dct_action_frequency.py`
- Create/Modify: `claude/ph2d/analyze_dct_action_frequency.py`

- [ ] **Step 1: Write tests for DCT round trip and band metrics**

Create tests that verify:

```python
from claude.ph2d.analyze_dct_action_frequency import (
    _band_slices,
    _dct_time,
    _idct_time,
    _mean_band_energy,
)
```

Expected behavior:

- `_idct_time(_dct_time(x))` reconstructs `x`.
- `_band_slices(50)` returns `dc`, `low`, `mid`, and `high` ranges.
- `_mean_band_energy(coeffs, bands)` returns non-negative finite values.

- [ ] **Step 2: Run tests and verify import fails**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/claude/ph2d/test_dct_action_frequency.py
```

Expected: FAIL because `claude/ph2d/analyze_dct_action_frequency.py` does not exist yet.

### Task 2: Implement Analysis Script

**Files:**
- Create: `claude/ph2d/analyze_dct_action_frequency.py`

- [ ] **Step 1: Implement DCT helpers**

Functions:

- `_dct_time(array)`
- `_idct_time(coeffs)`
- `_band_slices(chunk_size, low_cutoff=5, mid_cutoff=15)`
- `_mean_band_energy(coeffs, bands)`

- [ ] **Step 2: Implement PH2D chunk sampling**

Use existing helpers from:

```python
from opentau.datasets.utils import load_info
from opentau.scripts.prepare_delta_action_stats import _compute_delta_action_chunks, _episode_parquet_path
```

Sample chunks from episodes grouped by `alignment_source_type` in `meta/episodes.jsonl`.

- [ ] **Step 3: Implement frequency summaries**

Compute:

- per-source band energy
- human/robot band distance by same response nearest matching
- per-dimension band energy and distance
- low/mid/high feature PCA scatter data

- [ ] **Step 4: Implement plots and tables**

Write:

```text
summary.md
manifest.json
tables/band_energy.csv
tables/band_similarity.csv
tables/per_dim_band_energy.csv
tables/per_dim_band_distance.csv
plots/mean_spectrum_delta.png
plots/band_energy_delta.png
plots/per_dim_band_distance_delta.png
plots/dct_feature_pca_delta.png
plots/example_reconstruction_delta_*.png
```

- [ ] **Step 5: Run tests**

Run:

```bash
/data/OpenTau/.venv/bin/python -m pytest -q tests/claude/ph2d/test_dct_action_frequency.py
```

Expected: PASS.

### Task 3: Run Smoke Experiment

**Files:**
- Outputs under: `/data/prework/experiments/ph2d_dct_frequency_analysis_v0/smoke`

- [ ] **Step 1: Run small PH2D analysis**

Run:

```bash
/data/OpenTau/.venv/bin/python claude/ph2d/analyze_dct_action_frequency.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --output-dir /data/prework/experiments/ph2d_dct_frequency_analysis_v0/smoke \
  --representation both \
  --chunk-size 50 \
  --max-episodes-per-source 16 \
  --max-starts-per-episode 16 \
  --sample-start-mask-key alignment.has_real_image_start \
  --seed 0
```

Expected:

- command exits successfully,
- `summary.md` exists,
- all table CSVs exist,
- all key plots exist.

- [ ] **Step 2: Inspect output summary**

Open:

```bash
sed -n '1,220p' /data/prework/experiments/ph2d_dct_frequency_analysis_v0/smoke/summary.md
```

Expected: summary reports number of human/robot chunks and low/mid/high similarity metrics.

### Task 4: Run Larger Diagnostic

**Files:**
- Outputs under: `/data/prework/experiments/ph2d_dct_frequency_analysis_v0/fullish`

- [ ] **Step 1: Run medium PH2D analysis**

Run:

```bash
/data/OpenTau/.venv/bin/python claude/ph2d/analyze_dct_action_frequency.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --output-dir /data/prework/experiments/ph2d_dct_frequency_analysis_v0/fullish \
  --representation both \
  --chunk-size 50 \
  --max-episodes-per-source 64 \
  --max-starts-per-episode 32 \
  --sample-start-mask-key alignment.has_real_image_start \
  --seed 0
```

Expected: larger visualizations are generated for manual research inspection.

### Task 5: Summarize Findings

**Files:**
- Modify: `/data/prework/experiments/ph2d_dct_frequency_analysis_v0/fullish/summary.md`

- [ ] **Step 1: Add short interpretation block**

Append a brief note explaining whether low-frequency human/robot coefficients look closer than high-frequency coefficients, based only on generated metrics.

- [ ] **Step 2: Report to user**

Final response should include:

- script path,
- output directory,
- which plots to inspect first,
- whether smoke/fullish runs succeeded.
