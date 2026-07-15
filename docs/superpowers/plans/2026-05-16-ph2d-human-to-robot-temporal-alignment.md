# PH2D Human-To-Robot Temporal Alignment Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a PH2D data-processing path where robot episodes remain unchanged, human episodes are temporally aligned toward the robot length distribution with MVM-DTW, images use nearest real frames, and OpenTau training samples start only from real-image-aligned rows.

**Architecture:** Add a separate conversion/processing script rather than modifying the original PH2D converter in place. The script reads an existing local LeRobot v2.1 PH2D dataset, writes a new v2.1 dataset root, copies robot episodes unchanged, rewrites human episodes with MVM-DTW time mapping to sampled same-task robot target lengths, and records per-row alignment metadata including `has_real_image_start`. OpenTau then gets a minimal dataset-side filter so rows with `has_real_image_start=False` are not sampled as training starts, while action chunks still come from the full resampled episode.

**Tech Stack:** Python, pandas/parquet, NumPy, dtw-python, OpenTau `LeRobotDataset`, LeRobot v2.1 metadata, pytest-style one-file tests.

---

## Files

- Create: `/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`
  - Reads a v2.1 PH2D dataset and writes a new v2.1 dataset with robot unchanged and human MVM-DTW aligned.
  - Adds metadata columns to each output parquet: `alignment.source_frame_float`, `alignment.source_frame_nearest`, `alignment.has_real_image_start`, `alignment.target_length`, `alignment.target_robot_episode`, `alignment.method`.
  - Recomputes `meta/episodes.jsonl` lengths and `meta/episodes_stats.jsonl`/`meta/stats.json` if available in local utilities.
- Create: `/data/OpenTau/tests/scripts/test_build_human_to_robot_aligned_v21.py`
  - Unit tests for target-length sampling, nearest-frame mask, MVM-DTW mapping monotonicity, and robot unchanged behavior.
- Modify: `/data/OpenTau/src/opentau/datasets/lerobot_dataset.py`
  - Add optional start-row filtering support for datasets with a boolean column such as `alignment.has_real_image_start`.
- Modify: `/data/OpenTau/src/opentau/configs/default.py`
  - Add optional `sample_start_mask_key: str | None = None` to `DatasetConfig`.
- Modify: `/data/OpenTau/src/opentau/datasets/factory.py`
  - Pass `sample_start_mask_key` from `DatasetConfig` into `LeRobotDataset`.
- Modify: `/data/OpenTau/src/opentau/datasets/dataset_mixture.py`
  - Ensure the sampler uses filtered dataset `__len__` and index mapping transparently, no mixture-level semantic change.
- Create: `/data/OpenTau/tests/datasets/test_lerobot_sample_start_mask.py`
  - Tests that `LeRobotDataset` samples only masked rows but still retrieves action chunks through full episode indices.
- Create: `/data/OpenTau/configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json`
  - New training config for aligned dataset.
- Create: `/data/OpenTau/claude/ph2d/validate_h2r_aligned_dataset.py`
  - Produces quick diagnostics: length distributions, image repeat ratio, max repeat run, static chunk counts, action-source acc.

---

### Task 1: Add Pure Alignment Utilities

**Files:**
- Create: `/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`
- Test: `/data/OpenTau/tests/scripts/test_build_human_to_robot_aligned_v21.py`

- [ ] **Step 1: Write failing tests for pure utility functions**

Add this test file:

```python
#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path('/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py')


def load_module():
    spec = importlib.util.spec_from_file_location('build_h2r_aligned', SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_nearest_real_image_mask_marks_first_use_only():
    mod = load_module()
    source_float = np.array([0.0, 0.2, 0.7, 1.1, 1.8, 1.9, 2.4], dtype=np.float32)
    nearest, mask = mod.nearest_frame_indices_and_first_use_mask(source_float, source_len=3)
    assert nearest.tolist() == [0, 0, 1, 1, 2, 2, 2]
    assert mask.tolist() == [True, False, True, False, True, False, False]


def test_sample_target_length_respects_stretch_limit():
    mod = load_module()
    rng = np.random.default_rng(0)
    robot_lengths = np.array([180, 220, 260, 320], dtype=np.int64)
    target = mod.sample_robot_target_length(robot_lengths, human_len=100, max_stretch=2.5, rng=rng)
    assert target in [180, 220]


def test_linear_resample_vector_preserves_endpoints():
    mod = load_module()
    values = np.array([[0.0, 0.0], [10.0, 20.0]], dtype=np.float32)
    out = mod.linear_resample(values, target_len=3)
    assert np.allclose(out, [[0.0, 0.0], [5.0, 10.0], [10.0, 20.0]])


def test_robot_passthrough_keeps_arrays_unchanged():
    mod = load_module()
    action = np.arange(20, dtype=np.float32).reshape(1, 20).repeat(4, axis=0)
    state = action + 1.0
    result = mod.build_passthrough_episode(state=state, action=action, source_type='robot')
    assert np.array_equal(result['observation.state'], state)
    assert np.array_equal(result['action'], action)
    assert result['alignment.method'] == 'robot_passthrough'
```

- [ ] **Step 2: Run test to verify it fails because the script does not exist yet**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/scripts/test_build_human_to_robot_aligned_v21.py
```

Expected: FAIL with `FileNotFoundError` for `build_human_to_robot_aligned_v21.py`.

- [ ] **Step 3: Implement pure utility functions**

Create `/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py` with these functions first:

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LEFT_XYZ = slice(0, 3)
RIGHT_XYZ = slice(10, 13)


def linear_resample(values: np.ndarray, target_len: int) -> np.ndarray:
    values = np.asarray(values)
    if len(values) == target_len:
        return values.copy()
    if len(values) == 1:
        return np.repeat(values, target_len, axis=0)
    old_t = np.linspace(0.0, 1.0, len(values), dtype=np.float64)
    new_t = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    flat = values.reshape(len(values), -1)
    out = np.stack([np.interp(new_t, old_t, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((target_len, *values.shape[1:])).astype(values.dtype, copy=False)


def path_length(xyz: np.ndarray) -> float:
    if len(xyz) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())


def normalize_xyz_for_alignment(xyz: np.ndarray) -> np.ndarray:
    local = xyz - xyz[0:1]
    scale = path_length(local)
    if scale < 1e-6:
        scale = float(np.linalg.norm(local, axis=1).max())
    return local / max(scale, 1e-6)


def active_xyz(action: np.ndarray, hand: str) -> np.ndarray:
    if hand == 'left':
        return action[:, LEFT_XYZ]
    if hand == 'right':
        return action[:, RIGHT_XYZ]
    raise ValueError(f'hand must be left or right, got {hand!r}')


def nearest_frame_indices_and_first_use_mask(source_frame_float: np.ndarray, source_len: int) -> tuple[np.ndarray, np.ndarray]:
    nearest = np.rint(source_frame_float).astype(np.int64)
    nearest = np.clip(nearest, 0, source_len - 1)
    mask = np.zeros(len(nearest), dtype=bool)
    seen: set[int] = set()
    for i, frame in enumerate(nearest.tolist()):
        if frame not in seen:
            mask[i] = True
            seen.add(frame)
    return nearest, mask


def sample_robot_target_length(
    robot_lengths: np.ndarray,
    *,
    human_len: int,
    max_stretch: float,
    rng: np.random.Generator,
) -> int:
    robot_lengths = np.asarray(robot_lengths, dtype=np.int64)
    allowed = robot_lengths[robot_lengths <= int(np.floor(human_len * max_stretch))]
    if len(allowed) == 0:
        allowed = np.asarray([min(int(robot_lengths.min()), max(human_len, 2))], dtype=np.int64)
    return int(rng.choice(allowed))


def build_passthrough_episode(*, state: np.ndarray, action: np.ndarray, source_type: str) -> dict[str, Any]:
    return {
        'observation.state': state.copy(),
        'action': action.copy(),
        'alignment.method': f'{source_type}_passthrough',
    }
```

- [ ] **Step 4: Run pure tests again**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/scripts/test_build_human_to_robot_aligned_v21.py
```

Expected: PASS.

---

### Task 2: Implement MVM-DTW Human Episode Resampling

**Files:**
- Modify: `/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`
- Test: `/data/OpenTau/tests/scripts/test_build_human_to_robot_aligned_v21.py`

- [ ] **Step 1: Add tests for MVM alignment behavior**

Append to the test file:

```python

def test_mvm_resample_outputs_target_length_and_monotonic_source_frames():
    mod = load_module()
    t_h = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    action = np.zeros((8, 20), dtype=np.float32)
    action[:, 10] = t_h
    action[:, 11] = t_h ** 2
    action[:, 12] = np.sin(t_h)
    state = action.copy()
    t_r = np.linspace(0.0, 1.0, 15, dtype=np.float32)
    template = np.stack([t_r, t_r ** 2, np.sin(t_r)], axis=1)

    result = mod.resample_human_episode_to_template(
        state=state,
        action=action,
        template_xyz=template,
        target_len=15,
        hand='right',
        method='mvm10',
        window_size=6,
    )

    assert result['action'].shape == (15, 20)
    assert result['observation.state'].shape == (15, 20)
    assert np.all(np.diff(result['alignment.source_frame_float']) >= -1e-6)
    assert result['alignment.source_frame_nearest'].shape == (15,)
    assert result['alignment.has_real_image_start'].dtype == bool
```

- [ ] **Step 2: Run the new test to verify it fails**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/scripts/test_build_human_to_robot_aligned_v21.py
```

Expected: FAIL with `AttributeError: module ... has no attribute 'resample_human_episode_to_template'`.

- [ ] **Step 3: Implement MVM-DTW resampling**

Add these functions to `/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`:

```python

def dtw_step_pattern(method: str):
    from dtw import mvmStepPattern, rabinerJuangStepPattern
    if method == 'mvm10':
        return mvmStepPattern(10)
    if method == 'mvm20':
        return mvmStepPattern(20)
    if method == 'rj5c':
        return rabinerJuangStepPattern(5, 'c', False)
    raise ValueError(f'Unsupported alignment method: {method}')


def dtw_path_to_template(query_xyz: np.ndarray, template_xyz: np.ndarray, *, method: str, window_size: int) -> list[tuple[int, int]]:
    from dtw import dtw, slantedBandWindow
    alignment = dtw(
        np.asarray(query_xyz, dtype=np.float64),
        np.asarray(template_xyz, dtype=np.float64),
        dist_method='euclidean',
        step_pattern=dtw_step_pattern(method),
        window_type=slantedBandWindow,
        window_args={'window_size': int(window_size)},
        keep_internals=True,
    )
    return [(int(i), int(j)) for i, j in zip(alignment.index1, alignment.index2)]


def mapped_source_phase_from_path(query_len: int, path: list[tuple[int, int]], target_len: int) -> np.ndarray:
    grouped: list[list[int]] = [[] for _ in range(target_len)]
    for qi, rj in path:
        if 0 <= rj < target_len:
            grouped[rj].append(qi)
    old_phase = np.linspace(0.0, 1.0, query_len, dtype=np.float64)
    ref_phase = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    mapped = np.empty(target_len, dtype=np.float64)
    for j, inds in enumerate(grouped):
        mapped[j] = float(np.mean(old_phase[inds])) if inds else np.nan
    valid = np.isfinite(mapped)
    if not valid.any():
        raise ValueError('DTW path did not map any reference index')
    if valid.sum() == 1:
        mapped[:] = mapped[valid][0]
    else:
        mapped = np.interp(ref_phase, ref_phase[valid], mapped[valid])
    return mapped.astype(np.float32)


def interpolate_by_phase(values: np.ndarray, phase: np.ndarray) -> np.ndarray:
    old_phase = np.linspace(0.0, 1.0, len(values), dtype=np.float64)
    flat = values.reshape(len(values), -1)
    out = np.stack([np.interp(phase, old_phase, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((len(phase), *values.shape[1:])).astype(values.dtype, copy=False)


def resample_human_episode_to_template(
    *,
    state: np.ndarray,
    action: np.ndarray,
    template_xyz: np.ndarray,
    target_len: int,
    hand: str,
    method: str,
    window_size: int,
) -> dict[str, Any]:
    query_xyz = normalize_xyz_for_alignment(active_xyz(action, hand))
    path = dtw_path_to_template(query_xyz, template_xyz, method=method, window_size=window_size)
    phase = mapped_source_phase_from_path(len(action), path, target_len)
    source_frame_float = phase * max(len(action) - 1, 1)
    source_frame_nearest, has_real_image_start = nearest_frame_indices_and_first_use_mask(
        source_frame_float, source_len=len(action)
    )
    return {
        'observation.state': interpolate_by_phase(state, phase),
        'action': interpolate_by_phase(action, phase),
        'alignment.source_frame_float': source_frame_float.astype(np.float32),
        'alignment.source_frame_nearest': source_frame_nearest.astype(np.int64),
        'alignment.has_real_image_start': has_real_image_start.astype(bool),
        'alignment.method': method,
    }
```

- [ ] **Step 4: Run tests**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/scripts/test_build_human_to_robot_aligned_v21.py
```

Expected: PASS.

---

### Task 3: Implement v2.1 Dataset Rewriter

**Files:**
- Modify: `/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`
- Test: `/data/OpenTau/tests/scripts/test_build_human_to_robot_aligned_v21.py`

- [ ] **Step 1: Add tests for parquet row construction**

Append to the test file:

```python

def test_build_output_dataframe_uses_nearest_images_and_alignment_columns():
    mod = load_module()
    source_df = __import__('pandas').DataFrame({
        'observation.state': [np.zeros(20, dtype=np.float32) for _ in range(3)],
        'action': [np.ones(20, dtype=np.float32) * i for i in range(3)],
        'timestamp': [0.0, 1 / 30, 2 / 30],
        'frame_index': [0, 1, 2],
        'episode_index': [5, 5, 5],
        'task_index': [0, 0, 0],
        'observation.images.left': ['img0', 'img1', 'img2'],
    })
    aligned = {
        'observation.state': np.zeros((5, 20), dtype=np.float32),
        'action': np.ones((5, 20), dtype=np.float32),
        'alignment.source_frame_nearest': np.array([0, 0, 1, 2, 2], dtype=np.int64),
        'alignment.source_frame_float': np.array([0.0, 0.4, 1.0, 1.6, 2.0], dtype=np.float32),
        'alignment.has_real_image_start': np.array([True, False, True, True, False]),
        'alignment.method': 'mvm10',
    }
    out = mod.build_output_dataframe_from_alignment(source_df, aligned, episode_index=9, fps=30)
    assert len(out) == 5
    assert out['episode_index'].tolist() == [9] * 5
    assert out['observation.images.left'].tolist() == ['img0', 'img0', 'img1', 'img2', 'img2']
    assert out['alignment.has_real_image_start'].tolist() == [True, False, True, True, False]
```

- [ ] **Step 2: Run test to verify failure**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/scripts/test_build_human_to_robot_aligned_v21.py
```

Expected: FAIL with missing `build_output_dataframe_from_alignment`.

- [ ] **Step 3: Implement dataframe construction**

Add:

```python

def build_output_dataframe_from_alignment(
    source_df: pd.DataFrame,
    aligned: dict[str, Any],
    *,
    episode_index: int,
    fps: int,
) -> pd.DataFrame:
    nearest = np.asarray(aligned['alignment.source_frame_nearest'], dtype=np.int64)
    out = source_df.iloc[nearest].reset_index(drop=True).copy()
    n = len(nearest)
    out['observation.state'] = list(np.asarray(aligned['observation.state'], dtype=np.float32))
    out['action'] = list(np.asarray(aligned['action'], dtype=np.float32))
    out['episode_index'] = int(episode_index)
    out['frame_index'] = np.arange(n, dtype=np.int64)
    out['timestamp'] = np.arange(n, dtype=np.float32) / float(fps)
    out['alignment.source_frame_float'] = np.asarray(aligned['alignment.source_frame_float'], dtype=np.float32)
    out['alignment.source_frame_nearest'] = nearest
    out['alignment.has_real_image_start'] = np.asarray(aligned['alignment.has_real_image_start'], dtype=bool)
    out['alignment.target_length'] = int(n)
    out['alignment.method'] = str(aligned['alignment.method'])
    return out
```

- [ ] **Step 4: Add CLI skeleton to rewrite a local v2.1 dataset**

Add parse/main functions:

```python

def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def episode_parquet_path(root: Path, episode_index: int) -> Path:
    info = read_json(root / 'meta' / 'info.json')
    chunk_index = episode_index // int(info['chunks_size'])
    path = root / info['data_path'].format(chunk_index=chunk_index, episode_index=episode_index)
    if path.is_file():
        return path
    matches = sorted((root / 'data').glob(f'**/episode_{episode_index:06d}.parquet'))
    if matches:
        return matches[0]
    raise FileNotFoundError(path)
```

- [ ] **Step 5: Run tests again**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/scripts/test_build_human_to_robot_aligned_v21.py
```

Expected: PASS.

---

### Task 4: Build Robot Templates and Rewrite Human Episodes

**Files:**
- Modify: `/data/OpenTau/claude/ph2d/build_human_to_robot_aligned_v21.py`

- [ ] **Step 1: Implement source/task lookup helpers**

Add:

```python

def load_episode_sources(root: Path) -> dict[int, dict[str, Any]]:
    payload = read_json(root / 'meta' / 'ph2d_episode_sources.json')
    return {int(row['episode_index']): row for row in payload['episodes']}


def task_text_by_index(root: Path) -> dict[int, str]:
    out = {}
    for row in read_jsonl(root / 'meta' / 'tasks.jsonl'):
        out[int(row['task_index'])] = str(row.get('task', row.get('task_label', row['task_index'])))
    return out


def group_robot_lengths_by_task(root: Path, sources: dict[int, dict[str, Any]]) -> dict[int, list[int]]:
    rows = read_jsonl(root / 'meta' / 'episodes.jsonl')
    grouped: dict[int, list[int]] = {}
    for row in rows:
        ep = int(row['episode_index'])
        if sources[ep]['source_type'] != 'robot':
            continue
        df = pd.read_parquet(episode_parquet_path(root, ep), columns=['task_index'])
        task_index = int(df['task_index'].iloc[0])
        grouped.setdefault(task_index, []).append(int(row['length']))
    return grouped
```

- [ ] **Step 2: Implement per-task robot template builder**

Add:

```python

def build_robot_template_for_task(
    root: Path,
    *,
    robot_episode_indices: list[int],
    hand: str,
) -> tuple[np.ndarray, int]:
    lengths = []
    normalized = []
    actions_by_ep = []
    for ep in robot_episode_indices:
        df = pd.read_parquet(episode_parquet_path(root, ep), columns=['action'])
        action = np.stack([np.asarray(x, dtype=np.float32) for x in df['action']], axis=0)
        actions_by_ep.append(action)
        lengths.append(len(action))
    target_len = int(np.median(lengths))
    for action in actions_by_ep:
        xyz = normalize_xyz_for_alignment(active_xyz(action, hand))
        normalized.append(linear_resample(xyz, target_len))
    return np.mean(np.stack(normalized, axis=0), axis=0).astype(np.float32), target_len
```

- [ ] **Step 3: Implement rewrite loop**

Add a `main()` that:

```python

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--hand', choices=['left', 'right'], default='right')
    parser.add_argument('--method', default='mvm10', choices=['mvm10', 'mvm20', 'rj5c'])
    parser.add_argument('--window-size', type=int, default=20)
    parser.add_argument('--max-stretch', type=float, default=2.5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.output_root.exists():
        if not args.overwrite:
            raise FileExistsError(args.output_root)
        shutil.rmtree(args.output_root)
    shutil.copytree(args.root / 'meta', args.output_root / 'meta')
    (args.output_root / 'data' / 'chunk-000').mkdir(parents=True, exist_ok=True)
    info = read_json(args.root / 'meta' / 'info.json')
    fps = int(info['fps'])
    sources = load_episode_sources(args.root)
    episodes_rows = read_jsonl(args.root / 'meta' / 'episodes.jsonl')
    robot_eps_by_task: dict[int, list[int]] = {}
    for row in episodes_rows:
        ep = int(row['episode_index'])
        if sources[ep]['source_type'] == 'robot':
            df = pd.read_parquet(episode_parquet_path(args.root, ep), columns=['task_index'])
            robot_eps_by_task.setdefault(int(df['task_index'].iloc[0]), []).append(ep)
    templates = {
        task: build_robot_template_for_task(args.root, robot_episode_indices=eps, hand=args.hand)
        for task, eps in robot_eps_by_task.items()
    }
    robot_lengths_by_task = group_robot_lengths_by_task(args.root, sources)
    rng = np.random.default_rng(args.seed)
    new_episode_rows = []
    new_sources = []
    for row in episodes_rows:
        ep = int(row['episode_index'])
        src = sources[ep]
        df = pd.read_parquet(episode_parquet_path(args.root, ep))
        task_index = int(df['task_index'].iloc[0])
        state = np.stack([np.asarray(x, dtype=np.float32) for x in df['observation.state']], axis=0)
        action = np.stack([np.asarray(x, dtype=np.float32) for x in df['action']], axis=0)
        if src['source_type'] == 'robot':
            out_df = df.copy()
            out_df['alignment.source_frame_float'] = np.arange(len(out_df), dtype=np.float32)
            out_df['alignment.source_frame_nearest'] = np.arange(len(out_df), dtype=np.int64)
            out_df['alignment.has_real_image_start'] = True
            out_df['alignment.target_length'] = len(out_df)
            out_df['alignment.method'] = 'robot_passthrough'
        else:
            template, _ = templates[task_index]
            target_len = sample_robot_target_length(
                np.asarray(robot_lengths_by_task[task_index], dtype=np.int64),
                human_len=len(df),
                max_stretch=args.max_stretch,
                rng=rng,
            )
            template_for_len = linear_resample(template, target_len)
            aligned = resample_human_episode_to_template(
                state=state,
                action=action,
                template_xyz=template_for_len,
                target_len=target_len,
                hand=args.hand,
                method=args.method,
                window_size=args.window_size,
            )
            out_df = build_output_dataframe_from_alignment(df, aligned, episode_index=ep, fps=fps)
        out_path = args.output_root / 'data' / 'chunk-000' / f'episode_{ep:06d}.parquet'
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(out_path, index=False)
        new_episode_rows.append({'episode_index': ep, 'tasks': row.get('tasks', []), 'length': len(out_df)})
        new_src = dict(src)
        new_src['num_frames'] = len(out_df)
        new_src['alignment_method'] = str(out_df['alignment.method'].iloc[0])
        new_sources.append(new_src)
    write_jsonl(args.output_root / 'meta' / 'episodes.jsonl', new_episode_rows)
    payload = read_json(args.root / 'meta' / 'ph2d_episode_sources.json')
    payload['episodes'] = new_sources
    (args.output_root / 'meta' / 'ph2d_episode_sources.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    info['data_path'] = 'data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet'
    info['chunks_size'] = 100000
    info['total_frames'] = int(sum(row['length'] for row in new_episode_rows))
    (args.output_root / 'meta' / 'info.json').write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
```

- [ ] **Step 4: Run a smoke conversion on a small copied subset**

Run:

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

Expected: output root exists and has `data/chunk-000/episode_*.parquet` plus updated meta. This first implementation can process the full dataset; if runtime is too high, add `--max-episodes` in a follow-up task.

---

### Task 5: Add Start-Row Mask Support to OpenTau Dataset

**Files:**
- Modify: `/data/OpenTau/src/opentau/configs/default.py`
- Modify: `/data/OpenTau/src/opentau/datasets/factory.py`
- Modify: `/data/OpenTau/src/opentau/datasets/lerobot_dataset.py`
- Test: `/data/OpenTau/tests/datasets/test_lerobot_sample_start_mask.py`

- [ ] **Step 1: Write failing unit test for index mapping**

Create `/data/OpenTau/tests/datasets/test_lerobot_sample_start_mask.py`:

```python
#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


def test_filter_indices_from_mask_keeps_only_true_rows():
    from opentau.datasets.lerobot_dataset import build_sample_start_indices
    mask = np.array([True, False, True, False, False, True])
    indices = build_sample_start_indices(mask)
    assert indices.tolist() == [0, 2, 5]
```

- [ ] **Step 2: Run test to verify failure**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/datasets/test_lerobot_sample_start_mask.py
```

Expected: FAIL because `build_sample_start_indices` is missing.

- [ ] **Step 3: Add config field**

In `src/opentau/configs/default.py`, add to `DatasetConfig`:

```python
sample_start_mask_key: str | None = None
```

Document it as: parquet boolean column used to restrict which rows may be sampled as observation/start frames.

- [ ] **Step 4: Pass config to dataset**

In `src/opentau/datasets/factory.py`, pass:

```python
sample_start_mask_key=cfg.sample_start_mask_key,
```

into `LeRobotDataset(...)`.

- [ ] **Step 5: Implement mask index mapping in LeRobotDataset**

In `src/opentau/datasets/lerobot_dataset.py`, add:

```python

def build_sample_start_indices(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return np.nonzero(mask)[0].astype(np.int64)
```

Modify `LeRobotDataset.__init__` signature to accept:

```python
sample_start_mask_key: str | None = None,
```

After loading `self.hf_dataset`, add:

```python
self.sample_start_mask_key = sample_start_mask_key
self.sample_start_indices: np.ndarray | None = None
if sample_start_mask_key is not None:
    if sample_start_mask_key not in self.hf_dataset.column_names:
        raise KeyError(f'sample_start_mask_key {sample_start_mask_key!r} not found in dataset columns')
    mask = np.asarray(self.hf_dataset.with_format('numpy')[sample_start_mask_key], dtype=bool)
    self.sample_start_indices = build_sample_start_indices(mask)
    if len(self.sample_start_indices) == 0:
        raise ValueError(f'sample_start_mask_key {sample_start_mask_key!r} produced zero valid rows')
```

Update `__len__`:

```python
def __len__(self):
    if getattr(self, 'sample_start_indices', None) is not None:
        return int(len(self.sample_start_indices))
    return self.num_frames
```

At the top of `__getitem__`, map local sampler index to real row index:

```python
if getattr(self, 'sample_start_indices', None) is not None:
    idx = int(self.sample_start_indices[int(idx)])
```

This preserves action chunk lookup because `_get_query_indices_soft` still uses the real row index and full `episode_data_index`.

- [ ] **Step 6: Run unit test**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python tests/datasets/test_lerobot_sample_start_mask.py
```

Expected: PASS.

---

### Task 6: Validate Aligned Dataset Diagnostics

**Files:**
- Create: `/data/OpenTau/claude/ph2d/validate_h2r_aligned_dataset.py`

- [ ] **Step 1: Implement diagnostics script**

Create script that:

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_json(path: Path):
    return json.loads(path.read_text())


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def episode_path(root: Path, ep: int) -> Path:
    info = read_json(root / 'meta' / 'info.json')
    p = root / info['data_path'].format(chunk_index=ep // int(info['chunks_size']), episode_index=ep)
    if p.is_file():
        return p
    matches = sorted((root / 'data').glob(f'**/episode_{ep:06d}.parquet'))
    if matches:
        return matches[0]
    raise FileNotFoundError(p)


def max_repeat_run(values: np.ndarray) -> int:
    best = 0
    cur = 0
    last = None
    for v in values.tolist():
        if v == last:
            cur += 1
        else:
            cur = 1
            last = v
        best = max(best, cur)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-csv', type=Path, required=True)
    args = parser.parse_args()
    sources = {int(r['episode_index']): r for r in read_json(args.root / 'meta' / 'ph2d_episode_sources.json')['episodes']}
    rows = []
    for ep_row in read_jsonl(args.root / 'meta' / 'episodes.jsonl'):
        ep = int(ep_row['episode_index'])
        df = pd.read_parquet(episode_path(args.root, ep))
        if 'alignment.source_frame_nearest' in df:
            nearest = df['alignment.source_frame_nearest'].to_numpy()
            unique = int(len(np.unique(nearest)))
            repeat_ratio = 1.0 - unique / max(len(nearest), 1)
            repeat_run = max_repeat_run(nearest)
        else:
            unique = len(df)
            repeat_ratio = 0.0
            repeat_run = 1
        rows.append({
            'episode_index': ep,
            'source_type': sources[ep]['source_type'],
            'length': len(df),
            'unique_source_images': unique,
            'image_repeat_ratio': repeat_ratio,
            'max_repeat_run': repeat_run,
            'valid_start_count': int(df.get('alignment.has_real_image_start', pd.Series([True] * len(df))).sum()),
        })
    out = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(out.groupby('source_type')[['length', 'image_repeat_ratio', 'max_repeat_run', 'valid_start_count']].mean())


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Run diagnostics**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python claude/ph2d/validate_h2r_aligned_dataset.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_smoke \
  --output-csv /data/ph2d_viz/h2r_mvm10_aligned_smoke/episode_alignment_summary.csv
```

Expected: CSV exists and prints grouped means. Human `image_repeat_ratio` should be nonzero; robot should be 0.

---

### Task 7: Add Training Config for Aligned Dataset

**Files:**
- Create: `/data/OpenTau/configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json`

- [ ] **Step 1: Copy an existing working global-response config**

Start from:

```bash
cp /data/OpenTau/configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_pi05.json \
   /data/OpenTau/configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json
```

- [ ] **Step 2: Edit dataset root and mask key**

In the new JSON, set each dataset entry to use the aligned root:

```json
"root": "/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10"
```

Add to each dataset entry:

```json
"sample_start_mask_key": "alignment.has_real_image_start"
```

Keep:

```json
"image_resample_strategy": "nearest",
"vector_resample_strategy": "linear"
```

Keep the same response mapping used by the current global-response experiment.

- [ ] **Step 3: Validate JSON parsing**

Run:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python -m json.tool configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json >/tmp/aligned_config.json
```

Expected: exit code 0.

---

### Task 8: End-to-End Smoke Test

**Files:**
- Uses files from Tasks 1-7.

- [ ] **Step 1: Build a smoke aligned dataset**

Run the conversion command from Task 4. If full conversion is too slow, add `--max-episodes 40` to the script and use it for smoke.

- [ ] **Step 2: Check one human parquet manually**

Run:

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

Expected: prints a human episode with repeated nearest frames and only first-use rows marked true.

- [ ] **Step 3: Try constructing the OpenTau dataset**

Run a minimal Python check after implementing mask support:

```bash
cd /data/OpenTau
/data/OpenTau/.venv/bin/python - <<'PY'
from opentau.configs.default import DatasetConfig
from opentau.configs.train import TrainPipelineConfig
from opentau.datasets.factory import make_dataset
# Use the actual train config once it exists; this placeholder confirms import paths only.
print('imports ok')
PY
```

Expected: `imports ok`.

- [ ] **Step 4: Run one training smoke step if GPU time permits**

Run with a tiny override:

```bash
cd /data/OpenTau
CUDA_VISIBLE_DEVICES=0,1 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --config_path configs/ph2d/train_ph2d_h2r_mvm10_aligned_global_response_pi05.json \
  --steps=20 \
  --save_freq=20 \
  --wandb.mode=offline
```

Expected: training reaches step 20 without dataset indexing errors.

---

## Review Checklist

- Robot parquet rows remain unchanged except alignment metadata columns.
- Human action/state are interpolated using MVM-DTW phase.
- Human images are selected by nearest real source frame.
- Only first use of each nearest source image has `alignment.has_real_image_start=True`.
- OpenTau sampler sees only valid start rows through `sample_start_mask_key`.
- Action chunks still use full episode indices after local-to-real index mapping.
- Diagnostics report image repeat ratio and max repeat run before training.
