# Pick Cube Action Diagnostic Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a static per-episode diagnostic report that lets us inspect pick-cube absolute actions, delta actions, and subtask timing side by side.

**Architecture:** Add one focused PH2D utility script that reads `subtask.jsonl` plus the pick-cube LeRobot parquet files, computes right-hand absolute and delta trajectories frame-by-frame, renders per-episode PNG diagnostics, and assembles a lightweight HTML index. Keep the math local to the script so the report is reproducible without touching training code.

**Tech Stack:** Python, pandas, numpy, matplotlib, pyarrow, standard library HTML/string rendering.

---

### Task 1: Build the action diagnostic data pipeline

**Files:**
- Create: `claude/ph2d/make_pick_cube_action_diagnostics.py`
- Test: `tests/claude/ph2d/test_make_pick_cube_action_diagnostics.py`

- [ ] **Step 1: Write the failing test**

```python
def test_delta_reconstruction_round_trip():
    state = ...
    action = ...
    delta = compute_right_hand_delta(state, action)
    recon = reconstruct_right_hand_action(state, delta)
    assert np.allclose(recon, action)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/claude/ph2d/test_make_pick_cube_action_diagnostics.py -v`
Expected: fail because the helper functions do not exist yet.

- [ ] **Step 3: Write minimal implementation**

Implement helpers for:
`load_subtask_annotations()`, `episode_parquet_path()`, `read_episode_arrays()`,
`compute_right_hand_delta()`, `reconstruct_right_hand_action()`,
`rotation_6d_to_matrix_np()`, `matrix_to_rotation_6d_np()`, and
`compute_rotation_angle_deg()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/claude/ph2d/test_make_pick_cube_action_diagnostics.py -v`
Expected: pass.

### Task 2: Render episode plots and HTML report

**Files:**
- Modify: `claude/ph2d/make_pick_cube_action_diagnostics.py`
- Create: `tests/claude/ph2d/test_make_pick_cube_action_diagnostics.py` (if not already created)

- [ ] **Step 1: Write the failing test**

```python
def test_segment_spans_cover_episode():
    segments = [{"start": 0, "subtask": "approach the cube"}, {"start": 10, "subtask": "pick up the cube"}]
    spans = build_segment_spans(segments, episode_length=20)
    assert spans[0] == (0, 10, "approach the cube")
    assert spans[1] == (10, 20, "pick up the cube")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/claude/ph2d/test_make_pick_cube_action_diagnostics.py -v`
Expected: fail until the span helper exists.

- [ ] **Step 3: Write minimal implementation**

Render one PNG per episode with:
- right-hand absolute xyz trajectory
- right-hand delta xyz trajectory
- right-hand rotation delta angle over time
- right-hand gripper over time
- shaded subtask spans from `subtask.jsonl`

Write an `index.html` that lists each episode card with source, prompt, subtask boundaries, and embedded PNGs.

- [ ] **Step 4: Run test to verify it passes**

Run: `python claude/ph2d/make_pick_cube_action_diagnostics.py --help`
Expected: CLI help shows dataset root, subtask JSONL, hand, and output directory options.

### Task 3: Verify on real pick-cube episodes

**Files:**
- Output only: `outputs/ph2d_manual_label/pick_cube/action_diagnostics/`

- [ ] **Step 1: Run the report generator on the 20 labeled episodes**
- [ ] **Step 2: Check that HTML and PNGs are created for both human and robot episodes**
- [ ] **Step 3: Open the HTML and confirm absolute vs delta trajectories are visible and the subtask spans line up with the expected frame ranges**
