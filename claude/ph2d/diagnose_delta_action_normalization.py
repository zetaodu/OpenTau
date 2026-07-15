#!/usr/bin/env python3
"""Diagnose whether ee-delta action stats match the actual training targets.

This script intentionally does not load PI0.5 or the FAST tokenizer.  It reads a
training config, samples the same LeRobot rows that the strict sampler can start
from, recomputes the delta action chunks, normalizes them with the dataset stats,
and reports whether the normalized targets are already large.

Example:

python claude/ph2d/diagnose_delta_action_normalization.py \
  --config configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json \
  --max-episodes-per-dataset 24 \
  --max-starts-per-episode 64
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from opentau.datasets.compute_stats import aggregate_stats
from opentau.datasets.utils import DEFAULT_CHUNK_SIZE, load_episodes_stats, load_info
from opentau.scripts.prepare_delta_action_stats import (
    _compute_delta_action_chunks,
    _episode_parquet_path,
    _parse_delta_mask,
    _parse_pose_slices,
)


EPS = 1e-8


def _as_numpy_stats(stats: dict[str, Any]) -> dict[str, np.ndarray]:
    return {key: np.asarray(value, dtype=np.float64) for key, value in stats.items()}


def _feature_names(info: dict, key: str, dim: int) -> list[str]:
    feature = info.get("features", {}).get(key, {})
    names = feature.get("names")
    if isinstance(names, list) and names and isinstance(names[0], list):
        flat_names = [str(name) for name in names[0]]
        if len(flat_names) == dim:
            return flat_names
    return [f"dim_{idx}" for idx in range(dim)]


def _vector_column(df: pd.DataFrame, key: str) -> np.ndarray:
    if key not in df.columns:
        raise KeyError(f"Column {key!r} is missing from parquet columns {list(df.columns)}")
    return np.stack([np.asarray(value, dtype=np.float64) for value in df[key].to_numpy()], axis=0)


def _choose_values(values: list[int], max_values: int | None, rng: np.random.Generator) -> list[int]:
    if max_values is None or max_values <= 0 or len(values) <= max_values:
        return values
    indices = np.sort(rng.choice(len(values), size=max_values, replace=False))
    return [values[int(idx)] for idx in indices]


def _dataset_action_stats(root: Path, episodes: list[int], action_key: str) -> dict[str, np.ndarray]:
    episodes_stats = load_episodes_stats(root)
    stats_list = []
    missing = []
    for episode_index in episodes:
        if episode_index not in episodes_stats:
            missing.append(episode_index)
            continue
        if action_key not in episodes_stats[episode_index]:
            raise KeyError(f"{action_key!r} is missing from stats for episode {episode_index} in {root}")
        stats_list.append({action_key: _as_numpy_stats(episodes_stats[episode_index][action_key])})

    if missing:
        preview = ", ".join(map(str, missing[:10]))
        raise KeyError(f"{len(missing)} requested episodes are missing from {root}/meta/episodes_stats.jsonl: {preview}")
    if not stats_list:
        raise ValueError(f"No stats found for requested episodes in {root}")
    return aggregate_stats(stats_list)[action_key]


def _mixture_action_stats(
    roots: list[Path],
    episode_lists: list[list[int]],
    weights: list[float],
    action_key: str,
) -> dict[str, np.ndarray]:
    per_dataset = [
        {action_key: _dataset_action_stats(root, episodes, action_key)}
        for root, episodes in zip(roots, episode_lists, strict=True)
    ]
    return aggregate_stats(per_dataset, weights=weights)[action_key]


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
            raise ValueError(f"Mask column {mask_key!r} must be bool or 0/1; got values {sorted(unique_values)}")
        mask = mask.astype(bool)
    return np.flatnonzero(mask)


def _sample_dataset_targets(
    *,
    root: Path,
    episodes: list[int],
    action_key: str,
    state_key: str,
    mask_key: str | None,
    chunk_size: int,
    delta_mode: str,
    delta_mask: list[bool] | None,
    pose_slices: list[tuple[int, int]] | None,
    max_episodes: int | None,
    max_starts: int | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, int]]:
    info = load_info(root)
    chosen_episodes = _choose_values(episodes, max_episodes, rng)

    all_targets: list[np.ndarray] = []
    total_starts = 0
    total_rows = 0
    columns = [state_key, action_key]
    if mask_key is not None:
        columns.append(mask_key)

    for episode_index in chosen_episodes:
        parquet_path = _episode_parquet_path(root, info, int(episode_index))
        df = pd.read_parquet(parquet_path, columns=columns)
        starts = _start_indices_from_mask(df, mask_key)
        starts = np.asarray(_choose_values(starts.astype(int).tolist(), max_starts, rng), dtype=np.int64)
        if len(starts) == 0:
            continue
        states = _vector_column(df, state_key)
        actions = _vector_column(df, action_key)
        targets = _compute_delta_action_chunks(
            states=states,
            actions=actions,
            chunk_size=chunk_size,
            delta_mask=delta_mask,
            delta_mode=delta_mode,
            pose_slices=pose_slices,
            start_indices=starts,
        )
        all_targets.append(targets)
        total_starts += len(starts)
        total_rows += len(targets)

    if not all_targets:
        raise ValueError(f"No targets sampled from {root}")

    return np.concatenate(all_targets, axis=0), {
        "episodes": len(chosen_episodes),
        "starts": total_starts,
        "target_rows": total_rows,
    }


def _report_targets(
    *,
    label: str,
    targets: np.ndarray,
    stats: dict[str, np.ndarray],
    names: list[str],
    top_k: int,
) -> None:
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    z = (targets - mean) / np.maximum(std, EPS)
    finite = np.isfinite(z)
    z_abs = np.abs(z[finite])
    z2_by_dim = np.nanmean(z**2, axis=0)
    raw_std = np.nanstd(targets, axis=0)
    raw_mean = np.nanmean(targets, axis=0)

    print(f"\n[{label}]")
    print(f"target rows: {len(targets)}  dims: {targets.shape[-1]}  finite ratio: {finite.mean():.6f}")
    print(f"normalized mean(z^2): {np.nanmean(z**2):.4f}")
    if len(z_abs):
        quantiles = np.quantile(z_abs, [0.5, 0.9, 0.99, 0.999])
        print(
            "|z| quantiles: "
            f"p50={quantiles[0]:.3f} p90={quantiles[1]:.3f} "
            f"p99={quantiles[2]:.3f} p999={quantiles[3]:.3f} max={np.nanmax(z_abs):.3f}"
        )
    print(
        "stats std summary: "
        f"min={np.nanmin(std):.6g} p10={np.nanquantile(std, 0.1):.6g} "
        f"median={np.nanmedian(std):.6g} max={np.nanmax(std):.6g}"
    )

    order = np.argsort(z2_by_dim)[::-1][:top_k]
    print("top normalized-MSE dims:")
    for dim in order:
        name = names[dim] if dim < len(names) else f"dim_{dim}"
        print(
            f"  {dim:02d} {name:>16s} "
            f"z2={z2_by_dim[dim]:10.3f} "
            f"raw_mean={raw_mean[dim]: .6f} raw_std={raw_std[dim]: .6f} "
            f"stat_mean={mean[dim]: .6f} stat_std={std[dim]: .6f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--state-key", default="observation.state")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--delta-mode", default=None, choices=["delta", "ee_delta"])
    parser.add_argument("--delta-mask", default=None)
    parser.add_argument("--pose-slices", default=None)
    parser.add_argument("--sample-start-mask-key", default=None)
    parser.add_argument("--max-episodes-per-dataset", type=int, default=24)
    parser.add_argument("--max-starts-per-episode", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text())
    policy_cfg = cfg.get("policy", {})
    mixture_cfg = cfg.get("dataset_mixture", {})
    datasets = mixture_cfg.get("datasets") or []
    if not datasets:
        raise ValueError(f"No dataset_mixture.datasets found in {args.config}")

    roots = [Path(dataset["root"]) for dataset in datasets]
    episode_lists = [list(map(int, dataset.get("episodes") or [])) for dataset in datasets]
    weights = mixture_cfg.get("weights") or mixture_cfg.get("dataset_weights") or [1.0 / len(datasets)] * len(datasets)
    if len(weights) != len(datasets):
        raise ValueError(f"dataset_weights length {len(weights)} does not match datasets length {len(datasets)}")

    chunk_size = int(args.chunk_size or policy_cfg.get("n_action_steps") or policy_cfg.get("chunk_size") or 50)
    # PI05 configs usually store the chunk as policy.chunk_size or policy.n_action_steps in different branches.
    chunk_size = int(policy_cfg.get("action_chunk_size", chunk_size))
    delta_mode = args.delta_mode or policy_cfg.get("action_representation", "delta")
    pose_slices = _parse_pose_slices(args.pose_slices)
    if pose_slices is None and policy_cfg.get("action_delta_pose_slices") is not None:
        pose_slices = [tuple(map(int, raw_slice)) for raw_slice in policy_cfg["action_delta_pose_slices"]]
    delta_mask = _parse_delta_mask(args.delta_mask)

    stats = _mixture_action_stats(roots, episode_lists, weights, args.action_key)
    info = load_info(roots[0])
    names = _feature_names(info, args.action_key, len(stats["mean"]))
    rng = np.random.default_rng(args.seed)

    print(f"config: {args.config}")
    print(f"delta_mode={delta_mode} chunk_size={chunk_size} pose_slices={pose_slices}")
    print(f"mixture roots: {[str(root) for root in roots]}")
    print(f"mixture weights: {weights}")

    combined_targets: list[np.ndarray] = []
    for dataset_idx, dataset in enumerate(datasets):
        root = Path(dataset["root"])
        mask_key = args.sample_start_mask_key or dataset.get("sample_start_mask_key")
        targets, counts = _sample_dataset_targets(
            root=root,
            episodes=episode_lists[dataset_idx],
            action_key=args.action_key,
            state_key=args.state_key,
            mask_key=mask_key,
            chunk_size=chunk_size,
            delta_mode=delta_mode,
            delta_mask=delta_mask,
            pose_slices=pose_slices,
            max_episodes=args.max_episodes_per_dataset,
            max_starts=args.max_starts_per_episode,
            rng=rng,
        )
        combined_targets.append(targets)
        print(
            f"\ndataset {dataset_idx}: root={root} mask={mask_key} "
            f"sampled_episodes={counts['episodes']} starts={counts['starts']} target_rows={counts['target_rows']}"
        )
        _report_targets(
            label=f"dataset {dataset_idx} normalized by mixture stats",
            targets=targets,
            stats=stats,
            names=names,
            top_k=args.top_k,
        )

    _report_targets(
        label="combined sampled targets normalized by mixture stats",
        targets=np.concatenate(combined_targets, axis=0),
        stats=stats,
        names=names,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
