#!/usr/bin/env python3
"""Analyze PH2D human/robot EEF action chunks in the DCT frequency domain.

This is an offline research diagnostic. It samples PH2D human and robot action
chunks, computes DCT coefficients along the time axis, and writes frequency-band
metrics plus visualizations. The goal is to inspect whether low-frequency
human/robot motion is more similar than high-frequency execution detail.

Example:

/data/OpenTau/.venv/bin/python claude/ph2d/analyze_dct_action_frequency.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --output-dir /data/prework/experiments/ph2d_dct_frequency_analysis_v0/smoke \
  --representation both \
  --chunk-size 50 \
  --max-episodes-per-source 16 \
  --max-starts-per-episode 16 \
  --sample-start-mask-key alignment.has_real_image_start
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import dct, idct

from opentau.datasets.utils import load_info
from opentau.scripts.prepare_delta_action_stats import (
    _compute_delta_action_chunks,
    _episode_parquet_path,
)


EPS = 1e-8
DEFAULT_POSE_SLICES = [(0, 9), (10, 19)]
FEATURE_GROUPS = {
    "left_xyz": slice(0, 3),
    "left_rot6d": slice(3, 9),
    "left_gripper": slice(9, 10),
    "right_xyz": slice(10, 13),
    "right_rot6d": slice(13, 19),
    "right_gripper": slice(19, 20),
}


@dataclass
class ChunkSet:
    source: str
    absolute: np.ndarray
    delta: np.ndarray
    metas: pd.DataFrame


def _dct_time(array: np.ndarray) -> np.ndarray:
    """Apply orthonormal DCT-II along the chunk time axis."""
    return dct(np.asarray(array, dtype=np.float64), type=2, axis=1, norm="ortho")


def _idct_time(coeffs: np.ndarray) -> np.ndarray:
    """Invert `_dct_time`."""
    return idct(np.asarray(coeffs, dtype=np.float64), type=2, axis=1, norm="ortho")


def _band_slices(chunk_size: int, low_cutoff: int = 5, mid_cutoff: int = 15) -> dict[str, slice]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if low_cutoff < 1:
        raise ValueError(f"low_cutoff must be >= 1, got {low_cutoff}")
    if mid_cutoff < low_cutoff:
        raise ValueError(f"mid_cutoff must be >= low_cutoff, got {mid_cutoff}")
    low_end = min(low_cutoff + 1, chunk_size)
    mid_end = min(mid_cutoff + 1, chunk_size)
    return {
        "dc": slice(0, 1),
        "low": slice(1, low_end),
        "mid": slice(low_end, mid_end),
        "high": slice(mid_end, chunk_size),
    }


def _extended_band_slices(chunk_size: int, low_cutoff: int = 5, mid_cutoff: int = 15) -> dict[str, slice]:
    base = _band_slices(chunk_size=chunk_size, low_cutoff=low_cutoff, mid_cutoff=mid_cutoff)
    return {
        "dc": base["dc"],
        "low_ac": base["low"],
        "dc_low": slice(base["dc"].start, base["low"].stop),
        "mid": base["mid"],
        "high": base["high"],
    }


def _mean_band_energy(coeffs: np.ndarray, bands: dict[str, slice]) -> dict[str, float]:
    values: dict[str, float] = {}
    for band, band_slice in bands.items():
        band_coeffs = coeffs[:, band_slice, :]
        if band_coeffs.shape[1] == 0:
            values[band] = 0.0
        else:
            values[band] = float(np.mean(band_coeffs**2))
    return values


def _group_feature_matrix(coeffs: np.ndarray, band_slice: slice, group_slice: slice) -> np.ndarray:
    values = coeffs[:, band_slice, group_slice]
    return values.reshape(values.shape[0], -1)


def _prefix_reconstruction_errors(
    chunks: np.ndarray,
    coeffs: np.ndarray,
    prefix_counts: list[int],
) -> dict[int, float]:
    errors: dict[int, float] = {}
    for raw_count in prefix_counts:
        count = int(min(max(raw_count, 1), coeffs.shape[1]))
        masked = np.zeros_like(coeffs)
        masked[:, :count, :] = coeffs[:, :count, :]
        reconstructed = _idct_time(masked)
        errors[count] = float(np.mean((reconstructed - chunks) ** 2))
    return errors


def _choose_values(values: list[int], max_values: int | None, rng: np.random.Generator) -> list[int]:
    if max_values is None or max_values <= 0 or len(values) <= max_values:
        return values
    indices = np.sort(rng.choice(len(values), size=max_values, replace=False))
    return [values[int(idx)] for idx in indices]


def _choose_values_with_required(
    values: list[int],
    max_values: int | None,
    rng: np.random.Generator,
    required_values: list[int] | None = None,
) -> list[int]:
    if required_values is None:
        return _choose_values(values, max_values, rng)
    value_set = set(values)
    required = [value for value in dict.fromkeys(required_values) if value in value_set]
    if max_values is None or max_values <= 0 or len(values) <= max_values:
        return values
    if len(required) >= max_values:
        return required[:max_values]
    remaining = [value for value in values if value not in set(required)]
    sampled = _choose_values(remaining, max_values - len(required), rng)
    return sorted([*required, *sampled])


def _vector_column(df: pd.DataFrame, key: str) -> np.ndarray:
    if key not in df.columns:
        raise KeyError(f"Column {key!r} is missing from parquet columns {list(df.columns)}")
    return np.stack([np.asarray(value, dtype=np.float64) for value in df[key].to_numpy()], axis=0)


def _string_column(df: pd.DataFrame, key: str, default: str = "") -> list[str]:
    if key not in df.columns:
        return [default] * len(df)
    return [default if pd.isna(value) else str(value) for value in df[key].to_numpy()]


def _start_indices_from_mask(df: pd.DataFrame, mask_key: str | None) -> np.ndarray:
    if mask_key is None:
        return np.arange(len(df), dtype=np.int64)
    if mask_key not in df.columns:
        raise KeyError(f"Mask column {mask_key!r} is missing from parquet columns {list(df.columns)}")
    mask = np.asarray(df[mask_key].to_numpy())
    if mask.ndim > 1:
        mask = np.squeeze(mask)
    if mask.ndim != 1:
        raise ValueError(f"Mask column {mask_key!r} must be 1D after squeeze, got {mask.shape}")
    if not np.issubdtype(mask.dtype, np.bool_):
        unique_values = set(np.unique(mask).tolist())
        if not unique_values.issubset({0, 1}):
            raise ValueError(f"Mask column {mask_key!r} must be bool or 0/1; got {sorted(unique_values)}")
        mask = mask.astype(bool)
    return np.flatnonzero(mask)


def _feature_names(info: dict[str, Any], key: str, dim: int) -> list[str]:
    feature = info.get("features", {}).get(key, {})
    names = feature.get("names")
    if isinstance(names, list) and names and isinstance(names[0], list):
        flat_names = [str(name) for name in names[0]]
        if len(flat_names) == dim:
            return flat_names
    return [f"dim_{idx}" for idx in range(dim)]


def _read_episode_rows(root: Path) -> pd.DataFrame:
    path = root / "meta" / "episodes.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if "alignment_source_type" not in df.columns:
        raise KeyError(f"{path} does not contain 'alignment_source_type'")
    return df


def _pad_chunk(chunk: np.ndarray, *, chunk_size: int) -> np.ndarray:
    if len(chunk) == 0:
        raise ValueError("Cannot pad an empty chunk")
    if len(chunk) >= chunk_size:
        return chunk[:chunk_size].copy()
    pad_rows = np.repeat(chunk[-1:, :], repeats=chunk_size - len(chunk), axis=0)
    return np.concatenate([chunk, pad_rows], axis=0)


def _sample_chunks_for_source(
    *,
    root: Path,
    source: str,
    episode_indices: list[int],
    action_key: str,
    state_key: str,
    response_key: str,
    sample_start_mask_key: str | None,
    chunk_size: int,
    max_episodes: int | None,
    max_starts: int | None,
    rng: np.random.Generator,
    episode_metadata: pd.DataFrame | None = None,
    required_episodes: list[int] | None = None,
) -> ChunkSet:
    info = load_info(root)
    chosen_episodes = _choose_values_with_required(episode_indices, max_episodes, rng, required_episodes)
    columns = [state_key, action_key]
    for optional_key in [response_key, sample_start_mask_key]:
        if optional_key and optional_key in info.get("features", {}):
            columns.append(optional_key)
    columns = list(dict.fromkeys(columns))

    absolute_chunks: list[np.ndarray] = []
    delta_chunks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    episode_meta_by_index: dict[int, dict[str, Any]] = {}
    if episode_metadata is not None and not episode_metadata.empty:
        for row in episode_metadata.to_dict("records"):
            episode_meta_by_index[int(row["episode_index"])] = row

    for episode_index in chosen_episodes:
        parquet_path = _episode_parquet_path(root, info, int(episode_index))
        df = pd.read_parquet(parquet_path, columns=columns)
        starts = _start_indices_from_mask(df, sample_start_mask_key)
        starts = np.asarray(_choose_values(starts.astype(int).tolist(), max_starts, rng), dtype=np.int64)
        if len(starts) == 0:
            continue

        states = _vector_column(df, state_key)
        actions = _vector_column(df, action_key)
        responses = _string_column(df, response_key)
        delta_flat = _compute_delta_action_chunks(
            states=states,
            actions=actions,
            chunk_size=chunk_size,
            delta_mask=None,
            delta_mode="ee_delta",
            pose_slices=DEFAULT_POSE_SLICES,
            start_indices=starts,
        )

        cursor = 0
        for start in starts.astype(np.int64).tolist():
            end = min(start + chunk_size, actions.shape[0])
            length = int(end - start)
            abs_chunk = _pad_chunk(actions[start:end], chunk_size=chunk_size)
            delta_chunk = _pad_chunk(delta_flat[cursor : cursor + length], chunk_size=chunk_size)
            cursor += length

            episode_meta = episode_meta_by_index.get(int(episode_index), {})
            target_robot_episode = episode_meta.get("alignment_target_robot_episode", np.nan)
            coarse_task = episode_meta.get("alignment_coarse_task", "")
            absolute_chunks.append(abs_chunk)
            delta_chunks.append(delta_chunk)
            meta_rows.append(
                {
                    "source": source,
                    "episode_index": int(episode_index),
                    "start_index": int(start),
                    "chunk_rows": length,
                    "response": responses[int(start)] if int(start) < len(responses) else "",
                    "target_robot_episode": int(target_robot_episode) if pd.notna(target_robot_episode) else -1,
                    "coarse_task": "" if pd.isna(coarse_task) else str(coarse_task),
                }
            )

    if not absolute_chunks:
        raise ValueError(f"No chunks sampled for source={source}")
    return ChunkSet(
        source=source,
        absolute=np.stack(absolute_chunks, axis=0),
        delta=np.stack(delta_chunks, axis=0),
        metas=pd.DataFrame(meta_rows),
    )


def _flatten_band(coeffs: np.ndarray, band_slice: slice) -> np.ndarray:
    band = coeffs[:, band_slice, :]
    return band.reshape(band.shape[0], -1)


def _safe_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), EPS)
    return np.sum(a * b, axis=1) / denom


def _distance_and_cosine_for_indices(
    *,
    human_features: np.ndarray,
    robot_features: np.ndarray,
    robot_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    selected_robot = robot_features[robot_indices]
    diff = selected_robot - human_features
    distances = np.sqrt(np.mean(diff**2, axis=1))
    cosine = _safe_cosine_similarity(human_features, selected_robot)
    return distances, cosine


def _nearest_robot_by_response(
    *,
    human_meta: pd.DataFrame,
    robot_meta: pd.DataFrame,
    human_features: np.ndarray,
    robot_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    robot_by_response = {
        str(response): group.index.to_numpy(dtype=np.int64)
        for response, group in robot_meta.groupby("response", dropna=False)
    }
    all_robot_indices = np.arange(len(robot_meta), dtype=np.int64)

    nearest = np.zeros(len(human_meta), dtype=np.int64)
    distances = np.zeros(len(human_meta), dtype=np.float64)
    cosine = np.zeros(len(human_meta), dtype=np.float64)
    same_response = np.zeros(len(human_meta), dtype=bool)
    for human_idx, row in human_meta.iterrows():
        candidates = robot_by_response.get(str(row["response"]))
        if candidates is None or len(candidates) == 0:
            candidates = all_robot_indices
            same = False
        else:
            same = True
        diff = robot_features[candidates] - human_features[int(human_idx)][None, :]
        candidate_dist = np.sqrt(np.mean(diff**2, axis=1))
        best_pos = int(np.argmin(candidate_dist))
        robot_idx = int(candidates[best_pos])
        nearest[int(human_idx)] = robot_idx
        distances[int(human_idx)] = float(candidate_dist[best_pos])
        cosine[int(human_idx)] = float(
            _safe_cosine_similarity(
                human_features[int(human_idx)][None, :],
                robot_features[robot_idx][None, :],
            )[0]
        )
        same_response[int(human_idx)] = same
    return nearest, distances, cosine, same_response


def _robot_indices_by_key(meta: pd.DataFrame, key: str) -> dict[str, np.ndarray]:
    if key not in meta.columns:
        return {}
    return {
        str(value): group.index.to_numpy(dtype=np.int64)
        for value, group in meta.groupby(key, dropna=False)
    }


def _nearest_robot_by_mode(
    *,
    human_meta: pd.DataFrame,
    robot_meta: pd.DataFrame,
    human_features: np.ndarray,
    robot_features: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    all_robot_indices = np.arange(len(robot_meta), dtype=np.int64)
    by_response = _robot_indices_by_key(robot_meta, "response")
    by_episode = _robot_indices_by_key(robot_meta, "episode_index")

    nearest = np.zeros(len(human_meta), dtype=np.int64)
    valid_mask = np.zeros(len(human_meta), dtype=bool)
    for human_idx, row in human_meta.iterrows():
        if mode in {"same_response_nearest", "same_response_random"}:
            candidates = by_response.get(str(row.get("response", "")), all_robot_indices)
        elif mode == "target_episode_nearest":
            target = row.get("target_robot_episode", np.nan)
            candidates = by_episode.get(str(int(target)), np.array([], dtype=np.int64)) if pd.notna(target) else np.array([], dtype=np.int64)
            if len(candidates) == 0:
                candidates = by_response.get(str(row.get("response", "")), all_robot_indices)
        elif mode == "any_response_nearest":
            candidates = all_robot_indices
        else:
            raise ValueError(f"Unsupported matching mode: {mode}")

        if len(candidates) == 0:
            candidates = all_robot_indices
        valid_mask[int(human_idx)] = len(candidates) > 0
        if mode == "same_response_random":
            nearest[int(human_idx)] = int(rng.choice(candidates))
        else:
            diff = robot_features[candidates] - human_features[int(human_idx)][None, :]
            distances = np.sqrt(np.mean(diff**2, axis=1))
            nearest[int(human_idx)] = int(candidates[int(np.argmin(distances))])

    distances, cosine = _distance_and_cosine_for_indices(
        human_features=human_features,
        robot_features=robot_features,
        robot_indices=nearest,
    )
    return nearest, distances, cosine, valid_mask


def _feature_rms_scale(human_features: np.ndarray, robot_features: np.ndarray) -> float:
    human_energy = float(np.mean(human_features**2))
    robot_energy = float(np.mean(robot_features**2))
    return math.sqrt(max(0.5 * (human_energy + robot_energy), EPS))


def _stratified_indices(
    meta: pd.DataFrame,
    *,
    max_rows: int | None,
    rng: np.random.Generator,
    key: str = "response",
    candidates: np.ndarray | None = None,
) -> np.ndarray:
    if candidates is None:
        candidates = np.arange(len(meta), dtype=np.int64)
    candidates = np.asarray(candidates, dtype=np.int64)
    if max_rows is None or max_rows <= 0 or len(candidates) <= max_rows:
        return candidates

    sub = meta.iloc[candidates].copy()
    sub["_orig_index"] = candidates
    groups = []
    group_key = key if key in sub.columns else "_fallback_group"
    if group_key == "_fallback_group":
        sub[group_key] = "all"
    for _, group in sub.groupby(group_key, dropna=False):
        values = group["_orig_index"].to_numpy(dtype=np.int64)
        rng.shuffle(values)
        groups.append(values.tolist())

    selected: list[int] = []
    while len(selected) < max_rows and any(groups):
        next_groups = []
        for group_values in groups:
            if not group_values:
                continue
            selected.append(int(group_values.pop()))
            if len(selected) >= max_rows:
                break
            if group_values:
                next_groups.append(group_values)
        groups = next_groups
    return np.asarray(selected, dtype=np.int64)


def _frequency_energy_by_k(coeffs: np.ndarray) -> np.ndarray:
    return np.mean(coeffs**2, axis=(0, 2))


def _plot_mean_spectrum(
    *,
    output_path: Path,
    human_coeffs: np.ndarray,
    robot_coeffs: np.ndarray,
    title: str,
) -> None:
    human_energy = _frequency_energy_by_k(human_coeffs)
    robot_energy = _frequency_energy_by_k(robot_coeffs)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(human_energy, label="human", linewidth=2)
    ax.plot(robot_energy, label="robot", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("DCT frequency index k")
    ax.set_ylabel("mean coefficient energy")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_band_bars(output_path: Path, band_energy: pd.DataFrame, representation: str) -> None:
    subset = band_energy[band_energy["representation"] == representation]
    preferred_order = ["dc", "dc_low", "low_ac", "low", "mid", "high"]
    order = [band for band in preferred_order if band in set(subset["band"])]
    pivot = subset.pivot(index="band", columns="source", values="energy").reindex(order)
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title(f"{representation}: mean DCT band energy")
    ax.set_xlabel("frequency band")
    ax.set_ylabel("mean coefficient energy")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_per_dim_band_distance(output_path: Path, per_dim: pd.DataFrame, representation: str, feature_names: list[str]) -> None:
    subset = per_dim[per_dim["representation"] == representation]
    preferred_order = ["dc", "dc_low", "low_ac", "low", "mid", "high"]
    bands = [band for band in preferred_order if band in set(subset["band"])]
    dims = sorted(subset["dim"].unique())
    matrix = np.zeros((len(bands), len(dims)), dtype=np.float64)
    for row in subset.itertuples(index=False):
        matrix[bands.index(row.band), int(row.dim)] = float(row.mean_abs_energy_gap)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="magma")
    ax.set_title(f"{representation}: |human energy - robot energy| by dim/band")
    ax.set_yticks(np.arange(len(bands)))
    ax.set_yticklabels(bands)
    ax.set_xticks(np.arange(len(dims)))
    ax.set_xticklabels([feature_names[dim] if dim < len(feature_names) else f"dim_{dim}" for dim in dims], rotation=60, ha="right")
    fig.colorbar(im, ax=ax, label="absolute energy gap")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _pca_2d(array: np.ndarray) -> np.ndarray:
    centered = array - np.mean(array, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2].T
    return centered @ components


def _plot_dct_feature_pca(
    *,
    output_path: Path,
    human_coeffs: np.ndarray,
    robot_coeffs: np.ndarray,
    bands: dict[str, slice],
    representation: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    pca_bands = ["dc_low" if "dc_low" in bands else "low", "mid", "high"]
    for ax, band in zip(axes, pca_bands, strict=True):
        human_features = _flatten_band(human_coeffs, bands[band])
        robot_features = _flatten_band(robot_coeffs, bands[band])
        max_rows = min(len(human_features), len(robot_features), 400)
        features = np.concatenate([human_features[:max_rows], robot_features[:max_rows]], axis=0)
        coords = _pca_2d(features)
        ax.scatter(coords[:max_rows, 0], coords[:max_rows, 1], s=12, alpha=0.65, label="human")
        ax.scatter(coords[max_rows:, 0], coords[max_rows:, 1], s=12, alpha=0.65, label="robot")
        ax.set_title(f"{band} band")
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle(f"{representation}: PCA of DCT band features")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_group_similarity(output_path: Path, group_similarity: pd.DataFrame, representation: str) -> None:
    subset = group_similarity[
        (group_similarity["representation"] == representation)
        & (group_similarity["mode"] == "same_response_nearest")
        & (group_similarity["band"].isin(["dc_low", "low_ac", "mid", "high"]))
    ]
    if subset.empty:
        return
    groups = list(FEATURE_GROUPS)
    bands = ["dc_low", "low_ac", "mid", "high"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, metric, title in [
        (axes[0], "nearest_l2_normalized_mean", "normalized L2 lower is closer"),
        (axes[1], "nearest_cosine_mean", "cosine higher is closer"),
    ]:
        matrix = np.full((len(groups), len(bands)), np.nan, dtype=np.float64)
        for row in subset.itertuples(index=False):
            matrix[groups.index(row.group), bands.index(row.band)] = float(getattr(row, metric))
        im = ax.imshow(matrix, aspect="auto", cmap="viridis")
        ax.set_title(title)
        ax.set_xticks(np.arange(len(bands)))
        ax.set_xticklabels(bands, rotation=30, ha="right")
        ax.set_yticks(np.arange(len(groups)))
        ax.set_yticklabels(groups)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"{representation}: group band similarity")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_task_similarity(output_path: Path, task_similarity: pd.DataFrame, representation: str, *, top_n: int = 20) -> None:
    subset = task_similarity[
        (task_similarity["representation"] == representation)
        & (task_similarity["mode"] == "same_response_nearest")
        & (task_similarity["band"].isin(["dc_low", "high"]))
    ].copy()
    if subset.empty:
        return
    pivot = subset.pivot_table(index="response", columns="band", values="nearest_cosine_mean")
    if "dc_low" not in pivot.columns or "high" not in pivot.columns:
        return
    pivot = pivot.assign(gap=pivot["dc_low"] - pivot["high"]).sort_values("gap", ascending=False).head(top_n)
    labels = [text[:60] + ("..." if len(text) > 60 else "") for text in pivot.index.tolist()]
    y = np.arange(len(pivot))
    fig, ax = plt.subplots(figsize=(12, max(5, 0.35 * len(pivot))))
    ax.barh(y - 0.18, pivot["dc_low"], height=0.35, label="dc_low cosine")
    ax.barh(y + 0.18, pivot["high"], height=0.35, label="high cosine")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("nearest robot cosine")
    ax.set_title(f"{representation}: top tasks where low frequency exceeds high frequency")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_reconstruction_error(output_path: Path, reconstruction: pd.DataFrame, representation: str) -> None:
    subset = reconstruction[reconstruction["representation"] == representation]
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for source, group in subset.groupby("source"):
        group = group.sort_values("prefix_count")
        ax.plot(group["prefix_count"], group["mse"], marker="o", label=source)
    ax.set_xlabel("number of DCT coefficients kept")
    ax.set_ylabel("MSE reconstruction error")
    ax.set_yscale("log")
    ax.set_title(f"{representation}: DCT prefix reconstruction error")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_retrieval(output_path: Path, retrieval: pd.DataFrame, representation: str) -> None:
    subset = retrieval[retrieval["representation"] == representation]
    if subset.empty:
        return
    pivot = subset.pivot_table(index="band", columns="retrieval_scope", values="same_response_ratio")
    pivot = pivot.reindex(["dc", "dc_low", "low_ac", "mid", "high"])
    fig, ax = plt.subplots(figsize=(9, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("frequency band")
    ax.set_ylabel("same response retrieval ratio")
    ax.set_title(f"{representation}: nearest robot retrieval by DCT band")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _band_limited_reconstruction(coeffs: np.ndarray, band_slice: slice) -> np.ndarray:
    masked = np.zeros_like(coeffs)
    masked[:, band_slice, :] = coeffs[:, band_slice, :]
    return _idct_time(masked)


def _plot_example_reconstruction(
    *,
    output_path: Path,
    human_chunk: np.ndarray,
    robot_chunk: np.ndarray,
    human_coeff: np.ndarray,
    robot_coeff: np.ndarray,
    bands: dict[str, slice],
    title: str,
    dims: list[int],
    feature_names: list[str],
) -> None:
    band_names = ["original", "dc+low", "low_ac", "mid", "high"]
    fig, axes = plt.subplots(len(dims), len(band_names), figsize=(16, 3.2 * len(dims)), squeeze=False)
    t = np.arange(human_chunk.shape[0])
    for row_idx, dim in enumerate(dims):
        low_slice = bands["low_ac"] if "low_ac" in bands else bands["low"]
        dc_low_slice = bands["dc_low"] if "dc_low" in bands else slice(bands["dc"].start, bands["low"].stop)
        human_series = {
            "original": human_chunk[None, :, :],
            "dc+low": _band_limited_reconstruction(human_coeff[None, :, :], dc_low_slice),
            "low_ac": _band_limited_reconstruction(human_coeff[None, :, :], low_slice),
            "mid": _band_limited_reconstruction(human_coeff[None, :, :], bands["mid"]),
            "high": _band_limited_reconstruction(human_coeff[None, :, :], bands["high"]),
        }
        robot_series = {
            "original": robot_chunk[None, :, :],
            "dc+low": _band_limited_reconstruction(robot_coeff[None, :, :], dc_low_slice),
            "low_ac": _band_limited_reconstruction(robot_coeff[None, :, :], low_slice),
            "mid": _band_limited_reconstruction(robot_coeff[None, :, :], bands["mid"]),
            "high": _band_limited_reconstruction(robot_coeff[None, :, :], bands["high"]),
        }
        for col_idx, band in enumerate(band_names):
            ax = axes[row_idx, col_idx]
            ax.plot(t, human_series[band][0, :, dim], label="human", linewidth=2)
            ax.plot(t, robot_series[band][0, :, dim], label="robot", linewidth=2)
            ax.set_title(f"{band}: {feature_names[dim] if dim < len(feature_names) else f'dim_{dim}'}")
            ax.grid(alpha=0.25)
            if row_idx == 0 and col_idx == 0:
                ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_csvs(
    *,
    output_dir: Path,
    band_energy: pd.DataFrame,
    band_similarity: pd.DataFrame,
    per_dim_energy: pd.DataFrame,
    per_dim_distance: pd.DataFrame,
    chunk_matches: pd.DataFrame,
    group_similarity: pd.DataFrame,
    task_similarity: pd.DataFrame,
    reconstruction_error: pd.DataFrame,
    retrieval_by_band: pd.DataFrame,
) -> None:
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    band_energy.to_csv(tables_dir / "band_energy.csv", index=False)
    band_similarity.to_csv(tables_dir / "band_similarity.csv", index=False)
    per_dim_energy.to_csv(tables_dir / "per_dim_band_energy.csv", index=False)
    per_dim_distance.to_csv(tables_dir / "per_dim_band_distance.csv", index=False)
    chunk_matches.to_csv(tables_dir / "chunk_band_matches.csv", index=False)
    group_similarity.to_csv(tables_dir / "group_band_similarity.csv", index=False)
    task_similarity.to_csv(tables_dir / "task_band_similarity.csv", index=False)
    reconstruction_error.to_csv(tables_dir / "reconstruction_error.csv", index=False)
    retrieval_by_band.to_csv(tables_dir / "retrieval_by_band.csv", index=False)


def _markdown_table(df: pd.DataFrame, *, digits: int = 5) -> str:
    if df.empty:
        return "(empty)"

    def fmt(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)):
                return str(value)
            return f"{float(value):.{digits}g}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        return str(value).replace("|", "\\|").replace("\n", " ")

    headers = [str(col) for col in df.columns]
    rows = [[fmt(value) for value in row] for row in df.itertuples(index=False, name=None)]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    lines = [
        "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    lines.extend("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in rows)
    return "\n".join(lines)


def _write_summary(
    *,
    output_dir: Path,
    root: Path,
    human: ChunkSet,
    robot: ChunkSet,
    band_energy: pd.DataFrame,
    band_similarity: pd.DataFrame,
    per_dim_distance: pd.DataFrame,
    group_similarity: pd.DataFrame,
    task_similarity: pd.DataFrame,
    reconstruction_error: pd.DataFrame,
    retrieval_by_band: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    lines: list[str] = []
    lines.append("# PH2D DCT Action Frequency Analysis")
    lines.append("")
    lines.append(f"- root: `{root}`")
    lines.append(f"- output_dir: `{output_dir}`")
    lines.append(f"- representation: `{args.representation}`")
    lines.append(f"- chunk_size: `{args.chunk_size}`")
    lines.append(f"- sampled human chunks: `{len(human.metas)}`")
    lines.append(f"- sampled robot chunks: `{len(robot.metas)}`")
    lines.append(f"- sample_start_mask_key: `{args.sample_start_mask_key}`")
    lines.append("")

    lines.append("## Band Energy")
    lines.append("")
    lines.append(_markdown_table(band_energy))
    lines.append("")

    lines.append("## Same-Response Nearest Robot Similarity")
    lines.append("")
    lines.append(_markdown_table(band_similarity))
    lines.append("")

    if not retrieval_by_band.empty:
        lines.append("## Retrieval By Band")
        lines.append("")
        lines.append(_markdown_table(retrieval_by_band))
        lines.append("")

    if not group_similarity.empty:
        lines.append("## Group-Level Similarity: ee_delta same_response_nearest")
        lines.append("")
        group_view = group_similarity[
            (group_similarity["representation"] == "ee_delta")
            & (group_similarity["mode"] == "same_response_nearest")
            & (group_similarity["band"].isin(["dc_low", "low_ac", "mid", "high"]))
        ].sort_values(["group", "band"])
        lines.append(_markdown_table(group_view[["band", "group", "nearest_l2_normalized_mean", "nearest_cosine_mean"]].head(60)))
        lines.append("")

    if not reconstruction_error.empty:
        lines.append("## Prefix Reconstruction Error")
        lines.append("")
        recon_view = reconstruction_error[
            (reconstruction_error["representation"] == "ee_delta")
            & (reconstruction_error["prefix_count"].isin([1, 4, 8, 16, 32, args.chunk_size]))
        ].sort_values(["source", "prefix_count"])
        lines.append(_markdown_table(recon_view))
        lines.append("")

    if not task_similarity.empty:
        lines.append("## Top Task-Level Low-vs-High Gaps")
        lines.append("")
        task_view = task_similarity[
            (task_similarity["representation"] == "ee_delta")
            & (task_similarity["mode"] == "same_response_nearest")
            & (task_similarity["band"].isin(["dc_low", "high"]))
        ]
        if not task_view.empty:
            pivot = task_view.pivot_table(index="response", columns="band", values="nearest_cosine_mean")
            if "dc_low" in pivot.columns and "high" in pivot.columns:
                pivot = pivot.assign(low_minus_high=pivot["dc_low"] - pivot["high"]).sort_values("low_minus_high", ascending=False)
                lines.append(_markdown_table(pivot.reset_index().head(12)))
                lines.append("")

    lines.append("## Largest Per-Dim Band Energy Gaps")
    lines.append("")
    top = per_dim_distance.sort_values("mean_abs_energy_gap", ascending=False).head(16)
    lines.append(_markdown_table(top[["representation", "band", "dim", "name", "mean_abs_energy_gap"]]))
    lines.append("")

    for representation in sorted(band_similarity["representation"].unique()):
        subset = band_similarity[band_similarity["representation"] == representation]
        if subset.empty:
            continue
        low = subset[subset["band"] == "low"]
        if low.empty:
            low = subset[subset["band"] == "low_ac"]
        dc_low = subset[subset["band"] == "dc_low"]
        high = subset[subset["band"] == "high"]
        if low.empty or high.empty:
            continue
        low_dist = float(low["nearest_l2_normalized_mean"].iloc[0])
        high_dist = float(high["nearest_l2_normalized_mean"].iloc[0])
        low_cos = float(low["nearest_cosine_mean"].iloc[0])
        high_cos = float(high["nearest_cosine_mean"].iloc[0])
        dc_low_dist = float(dc_low["nearest_l2_normalized_mean"].iloc[0]) if not dc_low.empty else float("nan")
        dc_low_cos = float(dc_low["nearest_cosine_mean"].iloc[0]) if not dc_low.empty else float("nan")
        lines.append(f"## Quick Interpretation: {representation}")
        lines.append("")
        lines.append(f"- dc+low normalized nearest L2 mean: `{dc_low_dist:.6g}`")
        lines.append(f"- low-ac normalized nearest L2 mean: `{low_dist:.6g}`")
        lines.append(f"- high-band normalized nearest L2 mean: `{high_dist:.6g}`")
        lines.append(f"- dc+low nearest cosine mean: `{dc_low_cos:.6g}`")
        lines.append(f"- low-ac nearest cosine mean: `{low_cos:.6g}`")
        lines.append(f"- high-band nearest cosine mean: `{high_cos:.6g}`")
        if low_dist < high_dist and low_cos > high_cos:
            lines.append("- Initial signal: low-frequency human/robot DCT features look more similar than high-frequency features after scale normalization.")
        else:
            lines.append("- Initial signal: low-frequency similarity is not cleanly better under both normalized L2 and cosine; inspect plots before drawing conclusions.")
        lines.append("")

    lines.append("## Plots To Inspect First")
    lines.append("")
    lines.append("- `plots/mean_spectrum_ee_delta.png`: mean human/robot DCT spectrum for the PI05-style target.")
    lines.append("- `plots/band_energy_ee_delta.png`: low/mid/high energy split.")
    lines.append("- `plots/per_dim_band_distance_ee_delta.png`: which EEF dims differ by frequency band.")
    lines.append("- `plots/dct_feature_pca_ee_delta.png`: whether human/robot mix more in low/mid/high bands.")
    lines.append("- `plots/band_similarity_by_group_ee_delta.png`: group-level low/mid/high similarity.")
    lines.append("- `plots/band_similarity_by_task_top20_ee_delta.png`: task-level low-vs-high retrieval behavior.")
    lines.append("- `plots/reconstruction_error_curve_ee_delta.png`: how many DCT coefficients reconstruct actions.")
    lines.append("- `plots/retrieval_same_response_by_band_ee_delta.png`: whether low bands retrieve same-response robot chunks.")
    lines.append("- `plots/example_reconstruction_ee_delta_*.png`: original, dc+low trend, low AC, mid, and high reconstructions for concrete chunks.")
    lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines))


def _build_frequency_tables(
    *,
    representation: str,
    human_chunks: np.ndarray,
    robot_chunks: np.ndarray,
    human_meta: pd.DataFrame,
    robot_meta: pd.DataFrame,
    bands: dict[str, slice],
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    human_coeffs = _dct_time(human_chunks)
    robot_coeffs = _dct_time(robot_chunks)

    energy_rows = []
    for source, coeffs in [("human", human_coeffs), ("robot", robot_coeffs)]:
        for band, energy in _mean_band_energy(coeffs, bands).items():
            energy_rows.append({"representation": representation, "source": source, "band": band, "energy": energy})
    band_energy = pd.DataFrame(energy_rows)

    per_dim_energy_rows = []
    for source, coeffs in [("human", human_coeffs), ("robot", robot_coeffs)]:
        for band, band_slice in bands.items():
            band_coeffs = coeffs[:, band_slice, :]
            dim_energy = np.mean(band_coeffs**2, axis=(0, 1)) if band_coeffs.shape[1] else np.zeros(coeffs.shape[-1])
            for dim, value in enumerate(dim_energy):
                per_dim_energy_rows.append(
                    {
                        "representation": representation,
                        "source": source,
                        "band": band,
                        "dim": dim,
                        "name": feature_names[dim] if dim < len(feature_names) else f"dim_{dim}",
                        "energy": float(value),
                    }
                )
    per_dim_energy = pd.DataFrame(per_dim_energy_rows)

    distance_rows = []
    match_rows = []
    for band, band_slice in bands.items():
        human_features = _flatten_band(human_coeffs, band_slice)
        robot_features = _flatten_band(robot_coeffs, band_slice)
        band_scale = _feature_rms_scale(human_features, robot_features)
        nearest, distances, cosine, same_response = _nearest_robot_by_response(
            human_meta=human_meta,
            robot_meta=robot_meta,
            human_features=human_features,
            robot_features=robot_features,
        )
        distance_rows.append(
            {
                "representation": representation,
                "band": band,
                "nearest_l2_mean": float(np.mean(distances)),
                "nearest_l2_normalized_mean": float(np.mean(distances / band_scale)),
                "nearest_l2_p50": float(np.quantile(distances, 0.5)),
                "nearest_l2_p90": float(np.quantile(distances, 0.9)),
                "nearest_cosine_mean": float(np.mean(cosine)),
                "band_rms_scale": float(band_scale),
                "same_response_ratio": float(np.mean(same_response)),
            }
        )
        for human_idx in range(len(human_meta)):
            robot_idx = int(nearest[human_idx])
            match_rows.append(
                {
                    "representation": representation,
                    "band": band,
                    "human_index": human_idx,
                    "human_episode": int(human_meta.iloc[human_idx]["episode_index"]),
                    "human_start": int(human_meta.iloc[human_idx]["start_index"]),
                    "robot_index": robot_idx,
                    "robot_episode": int(robot_meta.iloc[robot_idx]["episode_index"]),
                    "robot_start": int(robot_meta.iloc[robot_idx]["start_index"]),
                    "response": str(human_meta.iloc[human_idx]["response"]),
                    "nearest_l2": float(distances[human_idx]),
                    "nearest_cosine": float(cosine[human_idx]),
                    "same_response_search": bool(same_response[human_idx]),
                }
            )

    per_dim_distance_rows = []
    pivot = per_dim_energy.pivot_table(index=["representation", "band", "dim", "name"], columns="source", values="energy").reset_index()
    for row in pivot.itertuples(index=False):
        human_energy = float(getattr(row, "human", 0.0))
        robot_energy = float(getattr(row, "robot", 0.0))
        per_dim_distance_rows.append(
            {
                "representation": representation,
                "band": row.band,
                "dim": int(row.dim),
                "name": row.name,
                "human_energy": human_energy,
                "robot_energy": robot_energy,
                "mean_abs_energy_gap": abs(human_energy - robot_energy),
                "energy_ratio_human_over_robot": human_energy / max(robot_energy, EPS),
            }
        )

    return (
        band_energy,
        pd.DataFrame(distance_rows),
        per_dim_energy,
        pd.DataFrame(per_dim_distance_rows),
        pd.DataFrame(match_rows),
        human_coeffs,
        robot_coeffs,
    )


def _build_v1_tables(
    *,
    representation: str,
    human_chunks: np.ndarray,
    robot_chunks: np.ndarray,
    human_meta: pd.DataFrame,
    robot_meta: pd.DataFrame,
    bands: dict[str, slice],
    rng: np.random.Generator,
    max_v1_chunks: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if max_v1_chunks is not None and max_v1_chunks > 0:
        human_indices = _stratified_indices(human_meta, max_rows=max_v1_chunks, rng=rng, key="response")
        needed_responses = set(human_meta.iloc[human_indices]["response"].astype(str).tolist())
        required_robot = robot_meta.index[robot_meta["response"].astype(str).isin(needed_responses)].to_numpy(dtype=np.int64)
        robot_indices = _stratified_indices(
            robot_meta,
            max_rows=max_v1_chunks,
            rng=rng,
            key="response",
            candidates=required_robot if len(required_robot) else None,
        )
        human_chunks = human_chunks[human_indices]
        robot_chunks = robot_chunks[robot_indices]
        human_meta = human_meta.iloc[human_indices].reset_index(drop=True)
        robot_meta = robot_meta.iloc[robot_indices].reset_index(drop=True)

    human_coeffs = _dct_time(human_chunks)
    robot_coeffs = _dct_time(robot_chunks)
    modes = ["same_response_nearest", "same_response_random", "any_response_nearest", "target_episode_nearest"]

    group_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, Any]] = []

    for band, band_slice in bands.items():
        for group_name, group_slice in FEATURE_GROUPS.items():
            human_group = _group_feature_matrix(human_coeffs, band_slice, group_slice)
            robot_group = _group_feature_matrix(robot_coeffs, band_slice, group_slice)
            group_scale = _feature_rms_scale(human_group, robot_group)
            for mode in modes:
                _, distances, cosine, valid_mask = _nearest_robot_by_mode(
                    human_meta=human_meta,
                    robot_meta=robot_meta,
                    human_features=human_group,
                    robot_features=robot_group,
                    mode=mode,
                    rng=rng,
                )
                group_rows.append(
                    {
                        "representation": representation,
                        "band": band,
                        "group": group_name,
                        "mode": mode,
                        "count": int(np.sum(valid_mask)),
                        "nearest_l2_mean": float(np.mean(distances)),
                        "nearest_l2_normalized_mean": float(np.mean(distances / group_scale)),
                        "nearest_cosine_mean": float(np.mean(cosine)),
                    }
                )

        human_band = _flatten_band(human_coeffs, band_slice)
        robot_band = _flatten_band(robot_coeffs, band_slice)
        band_scale = _feature_rms_scale(human_band, robot_band)
        for scope, mode in [("any_response", "any_response_nearest"), ("same_response", "same_response_nearest")]:
            nearest, _, _, _ = _nearest_robot_by_mode(
                human_meta=human_meta,
                robot_meta=robot_meta,
                human_features=human_band,
                robot_features=robot_band,
                mode=mode,
                rng=rng,
            )
            retrieved_response = robot_meta.iloc[nearest]["response"].astype(str).to_numpy()
            human_response = human_meta["response"].astype(str).to_numpy()
            retrieved_episode = robot_meta.iloc[nearest]["episode_index"].astype(int).to_numpy()
            target_episode = human_meta["target_robot_episode"].astype(int).to_numpy()
            retrieval_rows.append(
                {
                    "representation": representation,
                    "band": band,
                    "retrieval_scope": scope,
                    "same_response_ratio": float(np.mean(retrieved_response == human_response)),
                    "target_episode_ratio": float(np.mean(retrieved_episode == target_episode)),
                }
            )

        for response, group in human_meta.groupby("response", dropna=False):
            human_indices = group.index.to_numpy(dtype=np.int64)
            if len(human_indices) < 2:
                continue
            for mode in ["same_response_nearest", "same_response_random", "target_episode_nearest"]:
                _, distances, cosine, valid_mask = _nearest_robot_by_mode(
                    human_meta=human_meta.iloc[human_indices].reset_index(drop=True),
                    robot_meta=robot_meta,
                    human_features=human_band[human_indices],
                    robot_features=robot_band,
                    mode=mode,
                    rng=rng,
                )
                task_rows.append(
                    {
                        "representation": representation,
                        "band": band,
                        "response": str(response),
                        "mode": mode,
                        "count": int(np.sum(valid_mask)),
                        "nearest_l2_mean": float(np.mean(distances)),
                        "nearest_l2_normalized_mean": float(np.mean(distances / band_scale)),
                        "nearest_cosine_mean": float(np.mean(cosine)),
                    }
                )

    prefix_counts = [1, 2, 4, 8, 16, 32, human_coeffs.shape[1]]
    reconstruction_rows = []
    for source, chunks, coeffs in [("human", human_chunks, human_coeffs), ("robot", robot_chunks, robot_coeffs)]:
        errors = _prefix_reconstruction_errors(chunks, coeffs, prefix_counts)
        full_variance = float(np.mean((chunks - np.mean(chunks, axis=1, keepdims=True)) ** 2))
        for prefix_count, mse in errors.items():
            reconstruction_rows.append(
                {
                    "representation": representation,
                    "source": source,
                    "prefix_count": int(prefix_count),
                    "mse": float(mse),
                    "mse_over_temporal_variance": float(mse / max(full_variance, EPS)),
                }
            )

    return (
        pd.DataFrame(group_rows),
        pd.DataFrame(task_rows),
        pd.DataFrame(reconstruction_rows),
        pd.DataFrame(retrieval_rows),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--state-key", default="observation.state")
    parser.add_argument("--response-key", default="response")
    parser.add_argument("--representation", choices=["absolute", "ee_delta", "both"], default="both")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--low-cutoff", type=int, default=5)
    parser.add_argument("--mid-cutoff", type=int, default=15)
    parser.add_argument("--sample-start-mask-key", default="alignment.has_real_image_start")
    parser.add_argument("--max-episodes-per-source", type=int, default=64)
    parser.add_argument("--max-starts-per-episode", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-examples", type=int, default=4)
    parser.add_argument(
        "--max-v1-diagnostic-chunks",
        type=int,
        default=512,
        help="Limit expensive v1 group/task/retrieval diagnostics while keeping core band tables on all sampled chunks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    info = load_info(root)
    feature_names = _feature_names(info, args.action_key, dim=20)
    episodes = _read_episode_rows(root)
    human_episodes = episodes[episodes["alignment_source_type"].astype(str) == "human"]["episode_index"].astype(int).tolist()
    robot_episodes = episodes[episodes["alignment_source_type"].astype(str) == "robot"]["episode_index"].astype(int).tolist()
    if not human_episodes or not robot_episodes:
        raise ValueError(f"Need both human and robot episodes, got human={len(human_episodes)} robot={len(robot_episodes)}")

    human = _sample_chunks_for_source(
        root=root,
        source="human",
        episode_indices=human_episodes,
        action_key=args.action_key,
        state_key=args.state_key,
        response_key=args.response_key,
        sample_start_mask_key=args.sample_start_mask_key,
        chunk_size=args.chunk_size,
        max_episodes=args.max_episodes_per_source,
        max_starts=args.max_starts_per_episode,
        rng=rng,
        episode_metadata=episodes,
    )
    human_target_episodes = (
        human.metas["target_robot_episode"].dropna().astype(int).loc[lambda series: series >= 0].drop_duplicates().tolist()
        if "target_robot_episode" in human.metas.columns
        else []
    )
    robot = _sample_chunks_for_source(
        root=root,
        source="robot",
        episode_indices=robot_episodes,
        action_key=args.action_key,
        state_key=args.state_key,
        response_key=args.response_key,
        sample_start_mask_key=None,
        chunk_size=args.chunk_size,
        max_episodes=args.max_episodes_per_source,
        max_starts=args.max_starts_per_episode,
        rng=rng,
        episode_metadata=episodes,
        required_episodes=human_target_episodes,
    )

    bands = _extended_band_slices(args.chunk_size, low_cutoff=args.low_cutoff, mid_cutoff=args.mid_cutoff)
    representations = ["absolute", "ee_delta"] if args.representation == "both" else [args.representation]

    band_energy_tables = []
    band_similarity_tables = []
    per_dim_energy_tables = []
    per_dim_distance_tables = []
    chunk_match_tables = []
    group_similarity_tables = []
    task_similarity_tables = []
    reconstruction_error_tables = []
    retrieval_tables = []
    coeffs_by_rep: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for representation in representations:
        human_chunks = human.absolute if representation == "absolute" else human.delta
        robot_chunks = robot.absolute if representation == "absolute" else robot.delta
        (
            band_energy,
            band_similarity,
            per_dim_energy,
            per_dim_distance,
            chunk_matches,
            human_coeffs,
            robot_coeffs,
        ) = _build_frequency_tables(
            representation=representation,
            human_chunks=human_chunks,
            robot_chunks=robot_chunks,
            human_meta=human.metas,
            robot_meta=robot.metas,
            bands=bands,
            feature_names=feature_names,
        )
        band_energy_tables.append(band_energy)
        band_similarity_tables.append(band_similarity)
        per_dim_energy_tables.append(per_dim_energy)
        per_dim_distance_tables.append(per_dim_distance)
        chunk_match_tables.append(chunk_matches)
        coeffs_by_rep[representation] = (human_coeffs, robot_coeffs)

        group_similarity, task_similarity, reconstruction_error, retrieval_by_band = _build_v1_tables(
            representation=representation,
            human_chunks=human_chunks,
            robot_chunks=robot_chunks,
            human_meta=human.metas,
            robot_meta=robot.metas,
            bands=bands,
            rng=rng,
            max_v1_chunks=args.max_v1_diagnostic_chunks,
        )
        group_similarity_tables.append(group_similarity)
        task_similarity_tables.append(task_similarity)
        reconstruction_error_tables.append(reconstruction_error)
        retrieval_tables.append(retrieval_by_band)

        plots_dir = output_dir / "plots"
        _plot_mean_spectrum(
            output_path=plots_dir / f"mean_spectrum_{representation}.png",
            human_coeffs=human_coeffs,
            robot_coeffs=robot_coeffs,
            title=f"{representation}: mean DCT coefficient energy",
        )
        _plot_band_bars(plots_dir / f"band_energy_{representation}.png", band_energy, representation)
        _plot_per_dim_band_distance(plots_dir / f"per_dim_band_distance_{representation}.png", per_dim_distance, representation, feature_names)
        _plot_dct_feature_pca(
            output_path=plots_dir / f"dct_feature_pca_{representation}.png",
            human_coeffs=human_coeffs,
            robot_coeffs=robot_coeffs,
            bands=bands,
            representation=representation,
        )

        low_band_name = "dc_low" if "dc_low" in set(chunk_matches["band"]) else "low"
        low_matches = chunk_matches[chunk_matches["band"] == low_band_name].sort_values("nearest_l2").head(args.num_examples)
        for example_idx, row in enumerate(low_matches.itertuples(index=False)):
            human_idx = int(row.human_index)
            robot_idx = int(row.robot_index)
            human_chunks_for_rep = human.absolute if representation == "absolute" else human.delta
            robot_chunks_for_rep = robot.absolute if representation == "absolute" else robot.delta
            _plot_example_reconstruction(
                output_path=plots_dir / f"example_reconstruction_{representation}_{example_idx:02d}.png",
                human_chunk=human_chunks_for_rep[human_idx],
                robot_chunk=robot_chunks_for_rep[robot_idx],
                human_coeff=human_coeffs[human_idx],
                robot_coeff=robot_coeffs[robot_idx],
                bands=bands,
                title=(
                    f"{representation} low-band nearest match: "
                    f"H ep {row.human_episode} start {row.human_start} / "
                    f"R ep {row.robot_episode} start {row.robot_start}"
                ),
                dims=[10, 11, 12, 19],
                feature_names=feature_names,
            )

    band_energy_all = pd.concat(band_energy_tables, ignore_index=True)
    band_similarity_all = pd.concat(band_similarity_tables, ignore_index=True)
    per_dim_energy_all = pd.concat(per_dim_energy_tables, ignore_index=True)
    per_dim_distance_all = pd.concat(per_dim_distance_tables, ignore_index=True)
    chunk_matches_all = pd.concat(chunk_match_tables, ignore_index=True)
    group_similarity_all = pd.concat(group_similarity_tables, ignore_index=True)
    task_similarity_all = pd.concat(task_similarity_tables, ignore_index=True)
    reconstruction_error_all = pd.concat(reconstruction_error_tables, ignore_index=True)
    retrieval_all = pd.concat(retrieval_tables, ignore_index=True)

    _write_csvs(
        output_dir=output_dir,
        band_energy=band_energy_all,
        band_similarity=band_similarity_all,
        per_dim_energy=per_dim_energy_all,
        per_dim_distance=per_dim_distance_all,
        chunk_matches=chunk_matches_all,
        group_similarity=group_similarity_all,
        task_similarity=task_similarity_all,
        reconstruction_error=reconstruction_error_all,
        retrieval_by_band=retrieval_all,
    )

    plots_dir = output_dir / "plots"
    for representation in representations:
        _plot_group_similarity(plots_dir / f"band_similarity_by_group_{representation}.png", group_similarity_all, representation)
        _plot_task_similarity(plots_dir / f"band_similarity_by_task_top20_{representation}.png", task_similarity_all, representation)
        _plot_reconstruction_error(plots_dir / f"reconstruction_error_curve_{representation}.png", reconstruction_error_all, representation)
        _plot_retrieval(plots_dir / f"retrieval_same_response_by_band_{representation}.png", retrieval_all, representation)
    manifest = {
        "root": str(root),
        "output_dir": str(output_dir),
        "chunk_size": args.chunk_size,
        "low_cutoff": args.low_cutoff,
        "mid_cutoff": args.mid_cutoff,
        "sample_start_mask_key": args.sample_start_mask_key,
        "max_episodes_per_source": args.max_episodes_per_source,
        "max_starts_per_episode": args.max_starts_per_episode,
        "human_chunks": int(len(human.metas)),
        "robot_chunks": int(len(robot.metas)),
        "representations": representations,
        "bands": {key: [value.start, value.stop] for key, value in bands.items()},
        "max_v1_diagnostic_chunks": args.max_v1_diagnostic_chunks,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    _write_summary(
        output_dir=output_dir,
        root=root,
        human=human,
        robot=robot,
        band_energy=band_energy_all,
        band_similarity=band_similarity_all,
        per_dim_distance=per_dim_distance_all,
        group_similarity=group_similarity_all,
        task_similarity=task_similarity_all,
        reconstruction_error=reconstruction_error_all,
        retrieval_by_band=retrieval_all,
        args=args,
    )
    print(f"Wrote DCT action frequency analysis to {output_dir}")


if __name__ == "__main__":
    main()
