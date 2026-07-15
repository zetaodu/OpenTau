#!/usr/bin/env python3
"""Diagnose PH2D human-to-robot action chunk compatibility.

This script assumes the H2R-aligned PH2D dataset already exists. It reads a
training config, samples strict-sampler start rows from the human and robot
dataset entries, recomputes the same ee_delta chunks used by PI05, and measures
how close each human chunk is to its nearest same-response robot chunk.

Example:

python claude/ph2d/diagnose_action_compatibility.py \
  --config configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json \
  --output-dir /data/prework/experiments/ph2d_action_compatibility_v0 \
  --max-episodes-per-source 64 \
  --max-starts-per-episode 32
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from opentau.datasets.utils import load_info
from opentau.scripts.prepare_delta_action_stats import (
    _compute_delta_action_chunks,
    _episode_parquet_path,
    _parse_delta_mask,
    _parse_pose_slices,
)


EPS = 1e-8
POSE_GROUPS = {
    "left_xyz": slice(0, 3),
    "left_rot6d": slice(3, 9),
    "left_gripper": slice(9, 10),
    "right_xyz": slice(10, 13),
    "right_rot6d": slice(13, 19),
    "right_gripper": slice(19, 20),
}


@dataclass
class SourceChunks:
    source_label: str
    chunks: np.ndarray
    abs_chunks: np.ndarray
    flat: np.ndarray
    abs_flat: np.ndarray
    metas: pd.DataFrame


def _choose_values(values: list[int], max_values: int | None, rng: np.random.Generator) -> list[int]:
    if max_values is None or max_values <= 0 or len(values) <= max_values:
        return values
    indices = np.sort(rng.choice(len(values), size=max_values, replace=False))
    return [values[int(idx)] for idx in indices]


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
            raise ValueError(f"Mask column {mask_key!r} must be bool or 0/1; got values {sorted(unique_values)}")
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


def _resolve_chunk_size(args: argparse.Namespace, policy_cfg: dict[str, Any]) -> int:
    chunk_size = int(args.chunk_size or policy_cfg.get("n_action_steps") or policy_cfg.get("chunk_size") or 50)
    return int(policy_cfg.get("action_chunk_size", chunk_size))


def _resolve_pose_slices(args: argparse.Namespace, policy_cfg: dict[str, Any]) -> list[tuple[int, int]] | None:
    pose_slices = _parse_pose_slices(args.pose_slices)
    if pose_slices is None and policy_cfg.get("action_delta_pose_slices") is not None:
        pose_slices = [tuple(map(int, raw_slice)) for raw_slice in policy_cfg["action_delta_pose_slices"]]
    return pose_slices


def _sample_source_chunks(
    *,
    source_label: str,
    root: Path,
    episodes: list[int],
    action_key: str,
    state_key: str,
    response_key: str,
    mask_key: str | None,
    chunk_size: int,
    delta_mode: str,
    delta_mask: list[bool] | None,
    pose_slices: list[tuple[int, int]] | None,
    max_episodes: int | None,
    max_starts: int | None,
    rng: np.random.Generator,
) -> SourceChunks:
    info = load_info(root)
    chosen_episodes = _choose_values(episodes, max_episodes, rng)
    columns = [state_key, action_key]
    optional_columns = [response_key]
    if mask_key is not None:
        optional_columns.append(mask_key)
    available_features = info.get("features", {})
    columns.extend(column for column in optional_columns if column in available_features)

    all_chunks: list[np.ndarray] = []
    all_abs_chunks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for episode_index in chosen_episodes:
        parquet_path = _episode_parquet_path(root, info, int(episode_index))
        df = pd.read_parquet(parquet_path, columns=columns)
        starts = _start_indices_from_mask(df, mask_key)
        starts = np.asarray(_choose_values(starts.astype(int).tolist(), max_starts, rng), dtype=np.int64)
        if len(starts) == 0:
            continue

        states = _vector_column(df, state_key)
        actions = _vector_column(df, action_key)
        responses = _string_column(df, response_key)

        chunks = _compute_delta_action_chunks(
            states=states,
            actions=actions,
            chunk_size=chunk_size,
            delta_mask=delta_mask,
            delta_mode=delta_mode,
            pose_slices=pose_slices,
            start_indices=starts,
        )
        abs_chunks = []
        cursor = 0
        for start in starts.astype(np.int64).tolist():
            end = min(start + chunk_size, actions.shape[0])
            abs_chunk = actions[start:end].copy()
            abs_chunks.append(abs_chunk)
            length = end - start
            meta_rows.append(
                {
                    "source": source_label,
                    "root": str(root),
                    "episode_index": int(episode_index),
                    "start_index": int(start),
                    "chunk_rows": int(length),
                    "response": responses[int(start)] if int(start) < len(responses) else "",
                    "flat_start": int(cursor),
                    "flat_end": int(cursor + length),
                }
            )
            cursor += length

        all_chunks.append(chunks)
        all_abs_chunks.extend(abs_chunks)

    if not all_chunks:
        raise ValueError(f"No chunks sampled for source {source_label} from {root}")

    chunk_array = _pad_chunks(all_chunks=np.concatenate(all_chunks, axis=0), meta_rows=meta_rows, chunk_size=chunk_size)
    abs_chunk_array = _pad_chunks(
        all_chunks=np.concatenate(all_abs_chunks, axis=0),
        meta_rows=meta_rows,
        chunk_size=chunk_size,
    )
    metas = pd.DataFrame(meta_rows)
    flat = chunk_array.reshape(chunk_array.shape[0], -1)
    abs_flat = abs_chunk_array.reshape(abs_chunk_array.shape[0], -1)
    return SourceChunks(
        source_label=source_label,
        chunks=chunk_array,
        abs_chunks=abs_chunk_array,
        flat=flat,
        abs_flat=abs_flat,
        metas=metas,
    )


def _pad_chunks(*, all_chunks: np.ndarray, meta_rows: list[dict[str, Any]], chunk_size: int) -> np.ndarray:
    if all_chunks.ndim != 2:
        raise ValueError(f"Expected concatenated chunks to be 2D, got {all_chunks.shape}")
    dim = all_chunks.shape[-1]
    padded = np.zeros((len(meta_rows), chunk_size, dim), dtype=np.float64)
    cursor = 0
    for row_idx, row in enumerate(meta_rows):
        length = int(row["chunk_rows"])
        padded[row_idx, :length] = all_chunks[cursor : cursor + length]
        if length < chunk_size:
            padded[row_idx, length:] = all_chunks[cursor + length - 1]
        cursor += length
    return padded


def _safe_cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    denom = np.maximum(a_norm * b_norm, EPS)
    return 1.0 - np.sum(a * b, axis=1) / denom


def _group_mse(delta: np.ndarray, group_slice: slice) -> float:
    values = delta[:, group_slice]
    return float(np.mean(values**2))


def _nearest_same_response(
    *,
    human: SourceChunks,
    robot: SourceChunks,
    action_dim: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    robot_by_response: dict[str, np.ndarray] = {}
    for response, group in robot.metas.groupby("response", dropna=False):
        robot_by_response[str(response)] = group.index.to_numpy(dtype=np.int64)
    all_robot_indices = np.arange(len(robot.metas), dtype=np.int64)

    rows: list[dict[str, Any]] = []
    per_dim_errors: list[np.ndarray] = []
    for human_idx, human_row in human.metas.iterrows():
        response = str(human_row["response"])
        candidate_indices = robot_by_response.get(response)
        same_response = True
        if candidate_indices is None or len(candidate_indices) == 0:
            candidate_indices = all_robot_indices
            same_response = False

        human_flat = human.flat[int(human_idx)][None, :]
        robot_flat = robot.flat[candidate_indices]
        diff = robot_flat - human_flat
        delta_l2 = np.sqrt(np.mean(diff**2, axis=1))
        nearest_pos = int(np.argmin(delta_l2))
        robot_idx = int(candidate_indices[nearest_pos])

        abs_diff = robot.abs_flat[candidate_indices] - human.abs_flat[int(human_idx)][None, :]
        abs_l2 = np.sqrt(np.mean(abs_diff**2, axis=1))
        delta_cos = _safe_cosine_distance(human_flat.repeat(len(candidate_indices), axis=0), robot_flat)

        chunk_diff = human.chunks[int(human_idx)] - robot.chunks[robot_idx]
        dim_mse = np.mean(chunk_diff**2, axis=0)[:action_dim]
        per_dim_errors.append(dim_mse)

        nearest_robot = robot.metas.iloc[robot_idx]
        rows.append(
            {
                "human_index": int(human_idx),
                "human_episode": int(human_row["episode_index"]),
                "human_start": int(human_row["start_index"]),
                "response": response,
                "same_response_search": bool(same_response),
                "num_robot_candidates": int(len(candidate_indices)),
                "nearest_robot_index": robot_idx,
                "nearest_robot_episode": int(nearest_robot["episode_index"]),
                "nearest_robot_start": int(nearest_robot["start_index"]),
                "delta_l2": float(delta_l2[nearest_pos]),
                "absolute_l2": float(abs_l2[nearest_pos]),
                "delta_cosine_distance": float(delta_cos[nearest_pos]),
                "xyz_mse": _group_mse(chunk_diff, POSE_GROUPS["left_xyz"]) + _group_mse(chunk_diff, POSE_GROUPS["right_xyz"]),
                "rot6d_mse": _group_mse(chunk_diff, POSE_GROUPS["left_rot6d"])
                + _group_mse(chunk_diff, POSE_GROUPS["right_rot6d"]),
                "gripper_mse": _group_mse(chunk_diff, POSE_GROUPS["left_gripper"])
                + _group_mse(chunk_diff, POSE_GROUPS["right_gripper"]),
            }
        )

    score_df = pd.DataFrame(rows)
    median_delta = float(np.nanmedian(score_df["delta_l2"].to_numpy()))
    if not math.isfinite(median_delta) or median_delta <= 0:
        median_delta = 1.0
    score_df["compatibility_score"] = np.exp(-score_df["delta_l2"] / median_delta)

    q_low = float(score_df["compatibility_score"].quantile(1.0 / 3.0))
    q_high = float(score_df["compatibility_score"].quantile(2.0 / 3.0))
    score_df["compatibility_bucket"] = np.where(
        score_df["compatibility_score"] >= q_high,
        "high",
        np.where(score_df["compatibility_score"] >= q_low, "medium", "low"),
    )

    per_dim = np.stack(per_dim_errors, axis=0)
    per_dim_df = pd.DataFrame(per_dim, columns=[f"dim_{idx}" for idx in range(per_dim.shape[-1])])
    per_dim_df.insert(0, "human_index", score_df["human_index"].to_numpy())
    return score_df, per_dim_df


def _summary_table(values: pd.Series) -> dict[str, float]:
    arr = values.to_numpy(dtype=np.float64)
    return {
        "count": float(np.sum(np.isfinite(arr))),
        "mean": float(np.nanmean(arr)),
        "std": float(np.nanstd(arr)),
        "p10": float(np.nanquantile(arr, 0.1)),
        "p50": float(np.nanquantile(arr, 0.5)),
        "p90": float(np.nanquantile(arr, 0.9)),
        "p99": float(np.nanquantile(arr, 0.99)),
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
    }


def _markdown_table(df: pd.DataFrame, *, float_digits: int = 6) -> str:
    if df.empty:
        return "(empty)"

    def format_value(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)):
                return str(value)
            return f"{float(value):.{float_digits}g}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        text = "" if pd.isna(value) else str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    headers = [str(column) for column in df.columns]
    rows = [[format_value(value) for value in row] for row in df.itertuples(index=False, name=None)]
    widths = [
        max(len(headers[col_idx]), *(len(row[col_idx]) for row in rows))
        for col_idx in range(len(headers))
    ]

    header_line = "| " + " | ".join(headers[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"
    sep_line = "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _write_report(
    *,
    output_dir: Path,
    config_path: Path,
    human: SourceChunks,
    robot: SourceChunks,
    score_df: pd.DataFrame,
    per_dim_df: pd.DataFrame,
    feature_names: list[str],
    chunk_size: int,
    delta_mode: str,
    pose_slices: list[tuple[int, int]] | None,
) -> None:
    lines: list[str] = []
    lines.append("# PH2D Human-Robot Action Compatibility Report")
    lines.append("")
    lines.append(f"- config: `{config_path}`")
    lines.append(f"- output_dir: `{output_dir}`")
    lines.append(f"- delta_mode: `{delta_mode}`")
    lines.append(f"- chunk_size: `{chunk_size}`")
    lines.append(f"- pose_slices: `{pose_slices}`")
    lines.append(f"- sampled human chunks: `{len(human.metas)}`")
    lines.append(f"- sampled robot chunks: `{len(robot.metas)}`")
    lines.append("")

    lines.append("## Distance Summary")
    lines.append("")
    summary_rows = []
    for column in ["absolute_l2", "delta_l2", "delta_cosine_distance", "xyz_mse", "rot6d_mse", "gripper_mse"]:
        row = {"metric": column, **_summary_table(score_df[column])}
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    lines.append(_markdown_table(summary_df))
    lines.append("")

    abs_median = float(score_df["absolute_l2"].median())
    delta_median = float(score_df["delta_l2"].median())
    ratio = delta_median / max(abs_median, EPS)
    lines.append("## Calibration Sanity")
    lines.append("")
    lines.append(f"- median absolute_l2: `{abs_median:.6g}`")
    lines.append(f"- median delta_l2: `{delta_median:.6g}`")
    lines.append(f"- median delta/absolute ratio: `{ratio:.6g}`")
    if ratio < 1.0:
        lines.append("- Interpretation: ee_delta chunks are closer than absolute chunks under this metric.")
    else:
        lines.append("- Interpretation: ee_delta chunks are not closer than absolute chunks under this metric; inspect scaling and phases.")
    lines.append("")

    lines.append("## Compatibility Buckets")
    lines.append("")
    bucket_df = (
        score_df.groupby("compatibility_bucket")
        .agg(
            count=("compatibility_score", "count"),
            score_mean=("compatibility_score", "mean"),
            delta_l2_mean=("delta_l2", "mean"),
            absolute_l2_mean=("absolute_l2", "mean"),
            xyz_mse_mean=("xyz_mse", "mean"),
            rot6d_mse_mean=("rot6d_mse", "mean"),
            gripper_mse_mean=("gripper_mse", "mean"),
        )
        .reset_index()
    )
    lines.append(_markdown_table(bucket_df))
    lines.append("")

    lines.append("## Top Per-Dim Errors")
    lines.append("")
    dim_values = per_dim_df.drop(columns=["human_index"]).to_numpy(dtype=np.float64)
    dim_mean = np.nanmean(dim_values, axis=0)
    order = np.argsort(dim_mean)[::-1][:10]
    top_rows = []
    for dim in order:
        top_rows.append(
            {
                "dim": int(dim),
                "name": feature_names[dim] if dim < len(feature_names) else f"dim_{dim}",
                "mean_mse": float(dim_mean[dim]),
                "p90_mse": float(np.nanquantile(dim_values[:, dim], 0.9)),
            }
        )
    lines.append(_markdown_table(pd.DataFrame(top_rows)))
    lines.append("")

    lines.append("## Example Chunks")
    lines.append("")
    for bucket in ["high", "medium", "low"]:
        examples = score_df[score_df["compatibility_bucket"] == bucket].sort_values("compatibility_score", ascending=False)
        if bucket == "low":
            examples = score_df[score_df["compatibility_bucket"] == bucket].sort_values("compatibility_score", ascending=True)
        examples = examples.head(5)
        lines.append(f"### {bucket}")
        lines.append("")
        lines.append(
            _markdown_table(examples[
                [
                    "human_episode",
                    "human_start",
                    "nearest_robot_episode",
                    "nearest_robot_start",
                    "response",
                    "compatibility_score",
                    "delta_l2",
                    "absolute_l2",
                    "xyz_mse",
                    "rot6d_mse",
                    "gripper_mse",
                ]
            ])
        )
        lines.append("")

    lines.append("## Go / No-Go Notes")
    lines.append("")
    lines.append("- Go if high-compatibility examples are same-response and action distances look phase-consistent.")
    lines.append("- If gripper or rot6d dominates every low score, use group-specific weights before training.")
    lines.append("- This report does not train a model; it only validates whether compatibility-aware routing is plausible.")
    lines.append("")

    (output_dir / "human_robot_action_compatibility_report.md").write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--state-key", default="observation.state")
    parser.add_argument("--response-key", default="response")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--delta-mode", default=None, choices=["delta", "ee_delta"])
    parser.add_argument("--delta-mask", default=None)
    parser.add_argument("--pose-slices", default=None)
    parser.add_argument("--sample-start-mask-key", default=None)
    parser.add_argument("--max-episodes-per-source", type=int, default=64)
    parser.add_argument("--max-starts-per-episode", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text())
    policy_cfg = cfg.get("policy", {})
    mixture_cfg = cfg.get("dataset_mixture", {})
    datasets = mixture_cfg.get("datasets") or []
    if len(datasets) < 2:
        raise ValueError("Expected at least two dataset_mixture.datasets entries: human then robot")

    chunk_size = _resolve_chunk_size(args, policy_cfg)
    delta_mode = args.delta_mode or policy_cfg.get("action_representation", "delta")
    pose_slices = _resolve_pose_slices(args, policy_cfg)
    delta_mask = _parse_delta_mask(args.delta_mask)
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    root0 = Path(datasets[0]["root"])
    root1 = Path(datasets[1]["root"])
    info = load_info(root0)
    feature_names = _feature_names(info, args.action_key, 20)

    source_chunks = []
    for idx, label in [(0, "human"), (1, "robot")]:
        dataset = datasets[idx]
        mask_key = args.sample_start_mask_key or dataset.get("sample_start_mask_key")
        source_chunks.append(
            _sample_source_chunks(
                source_label=label,
                root=Path(dataset["root"]),
                episodes=list(map(int, dataset.get("episodes") or [])),
                action_key=args.action_key,
                state_key=args.state_key,
                response_key=args.response_key,
                mask_key=mask_key,
                chunk_size=chunk_size,
                delta_mode=delta_mode,
                delta_mask=delta_mask,
                pose_slices=pose_slices,
                max_episodes=args.max_episodes_per_source,
                max_starts=args.max_starts_per_episode,
                rng=rng,
            )
        )

    human, robot = source_chunks
    action_dim = min(20, human.chunks.shape[-1], robot.chunks.shape[-1])
    score_df, per_dim_df = _nearest_same_response(human=human, robot=robot, action_dim=action_dim)

    score_df.to_parquet(args.output_dir / "compatibility_scores.parquet", index=False)
    per_dim_df.to_csv(args.output_dir / "per_dim_error_by_chunk.csv", index=False)

    summary_rows = []
    for column in ["absolute_l2", "delta_l2", "delta_cosine_distance", "xyz_mse", "rot6d_mse", "gripper_mse"]:
        summary_rows.append({"metric": column, **_summary_table(score_df[column])})
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "action_distance_summary.csv", index=False)

    dim_values = per_dim_df.drop(columns=["human_index"]).to_numpy(dtype=np.float64)
    per_dim_summary = pd.DataFrame(
        {
            "dim": np.arange(dim_values.shape[-1], dtype=np.int64),
            "name": [feature_names[idx] if idx < len(feature_names) else f"dim_{idx}" for idx in range(dim_values.shape[-1])],
            "mean_mse": np.nanmean(dim_values, axis=0),
            "p50_mse": np.nanquantile(dim_values, 0.5, axis=0),
            "p90_mse": np.nanquantile(dim_values, 0.9, axis=0),
            "p99_mse": np.nanquantile(dim_values, 0.99, axis=0),
        }
    )
    per_dim_summary.to_csv(args.output_dir / "per_dim_error_summary.csv", index=False)

    _write_report(
        output_dir=args.output_dir,
        config_path=args.config,
        human=human,
        robot=robot,
        score_df=score_df,
        per_dim_df=per_dim_df,
        feature_names=feature_names,
        chunk_size=chunk_size,
        delta_mode=delta_mode,
        pose_slices=pose_slices,
    )

    manifest = {
        "config": str(args.config),
        "roots": [str(root0), str(root1)],
        "output_dir": str(args.output_dir),
        "chunk_size": chunk_size,
        "delta_mode": delta_mode,
        "pose_slices": pose_slices,
        "human_chunks": int(len(human.metas)),
        "robot_chunks": int(len(robot.metas)),
        "score_rows": int(len(score_df)),
        "median_absolute_l2": float(score_df["absolute_l2"].median()),
        "median_delta_l2": float(score_df["delta_l2"].median()),
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(json.dumps(manifest, indent=2))
    print(f"wrote report: {args.output_dir / 'human_robot_action_compatibility_report.md'}")


if __name__ == "__main__":
    main()
