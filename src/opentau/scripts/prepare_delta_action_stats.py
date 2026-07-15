#!/usr/bin/env python
#
# Copyright 2026 Tensor Auto Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare LeRobot v2.1 metadata stats for OpenPI-style delta-action training.

This script does not rewrite parquet actions.  It creates a dataset root whose
data/video files can point back to the source dataset, while
``meta/episodes_stats.jsonl`` stores statistics for the delta targets produced
by ``PI05Config(action_representation="delta")``.

python claude/ph2d/build_all_global_response_dataset.py \
  --src_root /data/ph2d/duzetao/ph2d_20dim_v21 \
  --dst_root /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response \
  --overwrite

python src/opentau/scripts/prepare_delta_action_stats.py \
  --root /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response \
  --copy-to /data/ph2d/duzetao/ph2d_20dim_v21_all_global_response_ee_delta_action_stats \
  --delta-mode ee_delta \
  --pose-slices "0:9,10:19" \
  --chunk-size 50 \
  --overwrite

# For strict sampler datasets, pass the same boolean start mask used during training:
python src/opentau/scripts/prepare_delta_action_stats.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --copy-to /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response_ee_delta_action_stats \
  --delta-mode ee_delta \
  --pose-slices "0:9,10:19" \
  --sample-start-mask-key alignment.has_real_image_start \
  --chunk-size 50 \
  --overwrite

CUDA_VISIBLE_DEVICES=0,1,2,3 opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config_4gpu.yaml \
  --config_path configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_pi05.json


"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from opentau.datasets.compute_stats import aggregate_stats
from opentau.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    EPISODES_STATS_PATH,
    STATS_PATH,
    load_episodes_stats,
    load_info,
    serialize_dict,
    write_jsonlines,
    write_stats,
)


def _parse_delta_mask(mask: str | None) -> list[bool] | None:
    if mask is None:
        return None

    values: list[bool] = []
    for raw_value in mask.split(","):
        value = raw_value.strip().lower()
        if value in {"1", "true", "t", "yes", "y"}:
            values.append(True)
        elif value in {"0", "false", "f", "no", "n"}:
            values.append(False)
        elif value:
            raise ValueError(f"Invalid delta mask value: {raw_value!r}")
    return values


def _parse_pose_slices(raw_slices: str | None) -> list[tuple[int, int]] | None:
    if raw_slices is None:
        return None

    slices: list[tuple[int, int]] = []
    for raw_slice in raw_slices.split(","):
        raw_slice = raw_slice.strip()
        if not raw_slice:
            continue
        try:
            start_text, end_text = raw_slice.split(":", maxsplit=1)
            start, end = int(start_text), int(end_text)
        except ValueError as exc:
            raise ValueError(f"Invalid pose slice {raw_slice!r}; expected START:END") from exc
        if end - start != 9:
            raise ValueError(f"Pose slice {raw_slice!r} must span exactly 9 dims")
        slices.append((start, end))

    return slices


def _feature_stats(array: np.ndarray) -> dict[str, np.ndarray]:
    if array.ndim == 1:
        array = array[:, None]
    return {
        "min": np.min(array, axis=0),
        "max": np.max(array, axis=0),
        "mean": np.mean(array, axis=0),
        "std": np.std(array, axis=0),
        "count": np.array([len(array)]),
    }


def _rotation_6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    a1, a2 = rot6d[..., :3], rot6d[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def _matrix_to_rotation_6d_np(matrix: np.ndarray) -> np.ndarray:
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def _delta_mask_array(delta_mask: list[bool] | None, dims: int) -> np.ndarray:
    if delta_mask is None:
        return np.ones(dims, dtype=bool)
    if len(delta_mask) > dims:
        raise ValueError(f"delta mask length {len(delta_mask)} exceeds shared state/action dim {dims}")

    mask = np.zeros(dims, dtype=bool)
    mask[: len(delta_mask)] = np.asarray(delta_mask, dtype=bool)
    return mask


def _compute_vector_delta_action_chunks(
    *,
    states: np.ndarray,
    actions: np.ndarray,
    chunk_size: int,
    delta_mask: list[bool] | None,
    start_indices: np.ndarray | None = None,
) -> np.ndarray:
    dims = min(states.shape[-1], actions.shape[-1])
    mask = _delta_mask_array(delta_mask, dims)
    if start_indices is None:
        start_indices = np.arange(actions.shape[0], dtype=np.int64)

    chunks: list[np.ndarray] = []
    for start in start_indices.astype(np.int64).tolist():
        end = min(start + chunk_size, actions.shape[0])
        chunk = actions[start:end].copy()
        chunk[:, :dims][:, mask] -= states[start, :dims][mask]
        chunks.append(chunk)

    if not chunks:
        return np.empty((0, actions.shape[-1]), dtype=actions.dtype)
    return np.concatenate(chunks, axis=0)


def _compute_ee_delta_action_chunks(
    *,
    states: np.ndarray,
    actions: np.ndarray,
    chunk_size: int,
    pose_slices: list[tuple[int, int]],
    start_indices: np.ndarray | None = None,
) -> np.ndarray:
    if start_indices is None:
        start_indices = np.arange(actions.shape[0], dtype=np.int64)

    chunks: list[np.ndarray] = []
    for start_idx in start_indices.astype(np.int64).tolist():
        end_idx = min(start_idx + chunk_size, actions.shape[0])
        chunk = actions[start_idx:end_idx].copy()
        state = states[start_idx]

        for start, end in pose_slices:
            if end > actions.shape[-1] or end > states.shape[-1]:
                raise ValueError(
                    f"pose slice {(start, end)} exceeds action/state dims {actions.shape[-1]}/{states.shape[-1]}"
                )
            state_xyz = state[start : start + 3]
            state_rot = _rotation_6d_to_matrix_np(state[start + 3 : end])
            action_xyz = chunk[:, start : start + 3]
            action_rot = _rotation_6d_to_matrix_np(chunk[:, start + 3 : end])

            delta_xyz = action_xyz - state_xyz
            delta_rot = state_rot.T @ action_rot
            chunk[:, start : start + 3] = delta_xyz
            chunk[:, start + 3 : end] = _matrix_to_rotation_6d_np(delta_rot)

        chunks.append(chunk)

    if not chunks:
        return np.empty((0, actions.shape[-1]), dtype=actions.dtype)
    return np.concatenate(chunks, axis=0)


def _compute_delta_action_chunks(
    *,
    states: np.ndarray,
    actions: np.ndarray,
    chunk_size: int,
    delta_mask: list[bool] | None,
    delta_mode: str = "delta",
    pose_slices: list[tuple[int, int]] | None = None,
    start_indices: np.ndarray | None = None,
) -> np.ndarray:
    if states.shape[0] != actions.shape[0]:
        raise ValueError(f"states/actions length mismatch: {states.shape[0]} vs {actions.shape[0]}")
    if states.shape[0] == 0:
        return np.empty((0, actions.shape[-1]), dtype=actions.dtype)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if start_indices is not None:
        start_indices = np.asarray(start_indices, dtype=np.int64)
        if start_indices.ndim != 1:
            raise ValueError(f"start_indices must be 1D, got shape {start_indices.shape}")
        if len(start_indices) and (start_indices.min() < 0 or start_indices.max() >= actions.shape[0]):
            raise ValueError(
                f"start_indices out of range for episode length {actions.shape[0]}: "
                f"min={start_indices.min()}, max={start_indices.max()}"
            )

    if delta_mode == "delta":
        return _compute_vector_delta_action_chunks(
            states=states,
            actions=actions,
            chunk_size=chunk_size,
            delta_mask=delta_mask,
            start_indices=start_indices,
        )
    if delta_mode == "ee_delta":
        if not pose_slices:
            raise ValueError("pose_slices must be provided for ee_delta stats")
        return _compute_ee_delta_action_chunks(
            states=states,
            actions=actions,
            chunk_size=chunk_size,
            pose_slices=pose_slices,
            start_indices=start_indices,
        )
    raise ValueError(f"Unsupported delta_mode: {delta_mode}")


def _vector_column(df: pd.DataFrame, key: str) -> np.ndarray:
    if key not in df.columns:
        raise KeyError(f"Column {key!r} is missing from parquet")
    return np.stack([np.asarray(value, dtype=np.float64) for value in df[key].to_numpy()], axis=0)


def _episode_parquet_path(root: Path, info: dict, episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size", DEFAULT_CHUNK_SIZE))
    chunk_index = episode_index // chunks_size
    data_path = info["data_path"]
    expected = root / data_path.format(
        episode_chunk=chunk_index,
        chunk_index=chunk_index,
        episode_index=episode_index,
    )
    if expected.is_file():
        return expected

    matches = sorted((root / "data").glob(f"chunk-*/episode_{episode_index:06d}.parquet"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileExistsError(f"Multiple parquet files found for episode {episode_index}: {matches}")
    raise FileNotFoundError(f"Parquet file not found for episode {episode_index}; expected {expected}")


def _prepare_output_root(src_root: Path, dst_root: Path, *, overwrite: bool, symlink_data: bool) -> None:
    src_root = src_root.resolve()
    if dst_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output root already exists: {dst_root}")
        if dst_root.resolve() == src_root:
            raise ValueError("Refusing to overwrite the source dataset root")
        shutil.rmtree(dst_root)

    dst_root.mkdir(parents=True)
    for child in src_root.iterdir():
        dst_child = dst_root / child.name
        if child.name == "meta":
            shutil.copytree(child, dst_child)
        elif symlink_data:
            os.symlink(child, dst_child, target_is_directory=child.is_dir())
        elif child.is_dir():
            shutil.copytree(child, dst_child)
        else:
            shutil.copy2(child, dst_child)


def _rewrite_action_stats(
    *,
    root: Path,
    action_key: str,
    state_key: str,
    sample_start_mask_key: str | None,
    chunk_size: int,
    delta_mask: list[bool] | None,
    delta_mode: str,
    pose_slices: list[tuple[int, int]] | None,
) -> None:
    info = load_info(root)
    episodes_stats = load_episodes_stats(root)
    rewritten_rows = []
    rewritten_stats = {}

    for episode_index in tqdm(sorted(episodes_stats), desc="delta action stats", unit="ep"):
        parquet_path = _episode_parquet_path(root, info, episode_index)
        columns = [state_key, action_key]
        if sample_start_mask_key is not None:
            columns.append(sample_start_mask_key)
        df = pd.read_parquet(parquet_path, columns=columns)
        states = _vector_column(df, state_key)
        actions = _vector_column(df, action_key)
        start_indices = None
        if sample_start_mask_key is not None:
            mask = np.asarray(df[sample_start_mask_key].to_numpy())
            if mask.ndim > 1:
                mask = np.squeeze(mask)
            if mask.ndim != 1:
                raise ValueError(
                    f"{sample_start_mask_key!r} must be a scalar boolean column; got shape {mask.shape}"
                )
            if not np.issubdtype(mask.dtype, np.bool_):
                unique_values = set(np.unique(mask).tolist())
                if not unique_values.issubset({0, 1}):
                    raise ValueError(
                        f"{sample_start_mask_key!r} must contain boolean or 0/1 values; "
                        f"got dtype={mask.dtype} values={sorted(unique_values)}"
                    )
                mask = mask.astype(bool)
            start_indices = np.flatnonzero(mask)
            if len(start_indices) == 0:
                raise ValueError(f"Episode {episode_index} has no True rows for {sample_start_mask_key!r}")
        delta_actions = _compute_delta_action_chunks(
            states=states,
            actions=actions,
            chunk_size=chunk_size,
            delta_mask=delta_mask,
            delta_mode=delta_mode,
            pose_slices=pose_slices,
            start_indices=start_indices,
        )

        ep_stats = dict(episodes_stats[episode_index])
        ep_stats[action_key] = _feature_stats(delta_actions)
        rewritten_stats[episode_index] = ep_stats
        rewritten_rows.append({"episode_index": episode_index, "stats": serialize_dict(ep_stats)})

    write_jsonlines(rewritten_rows, root / EPISODES_STATS_PATH)

    stats_path = root / STATS_PATH
    if stats_path.exists():
        write_stats(aggregate_stats(list(rewritten_stats.values())), root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Source LeRobot v2.1 dataset root.")
    parser.add_argument(
        "--copy-to",
        type=Path,
        required=True,
        help="Output dataset root with copied meta and symlinked data/videos by default.",
    )
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--state-key", default="observation.state")
    parser.add_argument(
        "--sample-start-mask-key",
        default=None,
        help=(
            "Optional boolean column restricting which row starts are used to compute action stats. "
            "Use the same key as DatasetConfig.sample_start_mask_key for strict sampler runs."
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--delta-mode", choices=["delta", "ee_delta"], default="delta")
    parser.add_argument(
        "--delta-mask",
        default=None,
        help="Comma-separated bool mask over action/state dims. None means all shared dims use deltas.",
    )
    parser.add_argument(
        "--pose-slices",
        default=None,
        help="Comma-separated 9D xyz+rot6d slices for ee_delta, e.g. '0:9,10:19'.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--copy-data",
        action="store_true",
        help="Physically copy non-meta files instead of symlinking them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_root = args.root.resolve()
    dst_root = args.copy_to.resolve()
    delta_mask = _parse_delta_mask(args.delta_mask)
    pose_slices = _parse_pose_slices(args.pose_slices)

    _prepare_output_root(
        src_root,
        dst_root,
        overwrite=args.overwrite,
        symlink_data=not args.copy_data,
    )
    _rewrite_action_stats(
        root=dst_root,
        action_key=args.action_key,
        state_key=args.state_key,
        sample_start_mask_key=args.sample_start_mask_key,
        chunk_size=args.chunk_size,
        delta_mask=delta_mask,
        delta_mode=args.delta_mode,
        pose_slices=pose_slices,
    )
    print(f"Wrote delta-action stats dataset root: {dst_root}")


if __name__ == "__main__":
    main()
