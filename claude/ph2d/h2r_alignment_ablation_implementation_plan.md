# H2R Alignment Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a controlled PH2D H2R ablation series that can test whether image, state, FAST action tokens, FAST CE, or flow MSE explain human/robot embedding separation.

**Architecture:** Keep existing PI05 behavior as the default. Add three explicit policy switches for ablation-only training, generate E0-E4 configs from one script, and document the intended interpretation.

**Tech Stack:** Python, PyTorch, draccus config dataclasses, OpenTau PI05, pytest.

---

### Task 1: Add PI05 ablation switches

**Files:**
- Modify: `src/opentau/policies/pi05/configuration_pi05.py`
- Modify: `src/opentau/policies/pi05/modeling_pi05.py`
- Test: `tests/policies/test_pi05_loss_weights.py`

- [x] Add tests for config validation and helper behavior.
- [x] Run the tests and confirm they fail before implementation.
- [x] Add `constant_image_inputs`, `zero_state_inputs`, and `include_discrete_actions_in_prefix` to `PI05Config`.
- [x] Apply zero state after input normalization.
- [x] Replace images with neutral 0.5 pixels before SigLIP normalization when requested.
- [x] Skip discrete action token prefix and FAST CE when requested.
- [x] Run the focused tests and confirm they pass.

### Task 2: Document the experiment series

**Files:**
- Create: `claude/ph2d/h2r_alignment_experiment_series.md`

- [x] Write the E0-E5 experiment table.
- [x] Record expected interpretation for each transition.
- [x] Add training and visualization protocol notes.

### Task 3: Generate E0-E4 configs

**Files:**
- Create: `claude/ph2d/write_h2r_alignment_ablation_configs.py`
- Create: `configs/ph2d/train_ph2d_align_E0_constant_image_zero_state_response_only_pi05.json`
- Create: `configs/ph2d/train_ph2d_align_E1_real_image_zero_state_response_only_pi05.json`
- Create: `configs/ph2d/train_ph2d_align_E2_real_image_real_state_response_only_pi05.json`
- Create: `configs/ph2d/train_ph2d_align_E3_real_image_real_state_response_fast_ce_pi05.json`
- Create: `configs/ph2d/train_ph2d_align_E4_full_6E_pi05.json`

- [ ] Add a config writer that reuses the current all-shared canonical prompt/response config.
- [ ] Set common data roots, shared human/robot episodes, 50/50 weights, prompt=response, response=response.
- [ ] Set per-experiment PI05 switches and loss weights.
- [ ] Run the writer and inspect the generated summary.

### Task 4: Verify

**Files:**
- Test: `tests/policies/test_pi05_loss_weights.py`
- Test: generated config JSON files

- [ ] Run focused PI05 ablation tests.
- [ ] Import and instantiate `PI05Config` for each generated config policy section.
- [ ] Confirm generated JSON files have expected loss weights and PI05 switches.

