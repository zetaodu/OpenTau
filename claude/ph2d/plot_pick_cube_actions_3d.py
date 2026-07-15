#!/usr/bin/env python3
"""Plot PH2D pick_cube action trajectories for source-data sanity checks."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

HAND_SLICES = {
    "left": slice(0, 3),
    "right": slice(10, 13),
}

SOURCE_COLORS = {
    "human": "tab:blue",
    "robot": "tab:orange",
}

AXIS_LABELS = {
    "x": "x right",
    "y": "y down",
    "z": "z forward",
}


def get_hand_slice(hand: str) -> slice:
    if hand not in HAND_SLICES:
        raise ValueError(f"Unknown hand={hand!r}; expected one of {sorted(HAND_SLICES)}")
    return HAND_SLICES[hand]


def load_chunks_size(dataset_root: Path) -> int:
    info_path = dataset_root / "meta" / "info.json"
    with info_path.open() as f:
        info = json.load(f)
    return int(info.get("chunks_size", 10000))


def episode_parquet_path(dataset_root: Path, episode_index: int, chunks_size: int) -> Path:
    chunk_idx = int(episode_index) // int(chunks_size)
    return dataset_root / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{int(episode_index):06d}.parquet"


def read_episode_arrays(dataset_root: Path, episode_index: int, chunks_size: int) -> tuple[np.ndarray, np.ndarray]:
    parquet_path = episode_parquet_path(dataset_root, episode_index, chunks_size)
    if not parquet_path.is_file():
        raise FileNotFoundError(parquet_path)
    df = pd.read_parquet(parquet_path, columns=["observation.state", "action"])
    state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    action = np.stack(df["action"].to_numpy()).astype(np.float32)
    if state.ndim != 2 or action.ndim != 2 or state.shape[1] < 20 or action.shape[1] < 20:
        raise ValueError(f"Expected state/action arrays with at least 20 dims, got {state.shape=} {action.shape=}")
    return state, action


def select_episodes(
    manifest: pd.DataFrame,
    coarse_task: str,
    sources: list[str],
    episodes_per_source: int,
) -> pd.DataFrame:
    selected = []
    for source in sources:
        rows = manifest[
            (manifest["coarse_task"] == coarse_task)
            & (manifest["source_type"] == source)
        ].copy()
        rows = rows.sort_values(["length", "episode_index"], ascending=[False, True]).head(episodes_per_source)
        selected.append(rows)
    if not selected:
        return pd.DataFrame(columns=manifest.columns)
    return pd.concat(selected, ignore_index=True)


def compute_lag_distances(state_xyz: np.ndarray, action_xyz: np.ndarray, lags: list[int]) -> dict[int, float]:
    distances: dict[int, float] = {}
    n = min(len(state_xyz), len(action_xyz))
    for lag in lags:
        lag = int(lag)
        if lag < 0:
            raise ValueError("lags must be non-negative")
        if n - lag <= 0:
            distances[lag] = float("nan")
            continue
        diff = action_xyz[: n - lag] - state_xyz[lag:n]
        distances[lag] = float(np.linalg.norm(diff, axis=1).mean())
    return distances


def summarize_episode(
    episode_index: int,
    source: str,
    embodiment: str,
    hand: str,
    state_full: np.ndarray,
    action_full: np.ndarray,
    lags: list[int],
) -> dict[str, float | int | str]:
    hand_slice = get_hand_slice(hand)
    state_xyz = state_full[:, hand_slice]
    action_xyz = action_full[:, hand_slice]
    residual = action_xyz - state_xyz
    residual_norm = np.linalg.norm(residual, axis=1)
    steps = np.linalg.norm(np.diff(action_xyz, axis=0), axis=1) if len(action_xyz) > 1 else np.array([0.0])
    span = np.ptp(action_xyz, axis=0)
    lag_distances = compute_lag_distances(state_xyz, action_xyz, lags)
    valid_lag_items = [(lag, dist) for lag, dist in lag_distances.items() if np.isfinite(dist)]
    best_lag, best_lag_dist = min(valid_lag_items, key=lambda item: item[1]) if valid_lag_items else (-1, float("nan"))

    row: dict[str, float | int | str] = {
        "episode_index": int(episode_index),
        "source": str(source),
        "embodiment": str(embodiment),
        "hand": hand,
        "length": int(len(action_xyz)),
        "best_lag": int(best_lag),
        "best_lag_dist_mean": float(best_lag_dist),
        "action_state_dist_mean": float(residual_norm.mean()),
        "action_state_dist_p95": float(np.percentile(residual_norm, 95)),
        "action_state_dist_max": float(residual_norm.max()),
        "action_step_mean": float(steps.mean()),
        "action_step_p95": float(np.percentile(steps, 95)),
        "action_step_max": float(steps.max()),
        "action_start_x": float(action_xyz[0, 0]),
        "action_start_y": float(action_xyz[0, 1]),
        "action_start_z": float(action_xyz[0, 2]),
        "action_end_x": float(action_xyz[-1, 0]),
        "action_end_y": float(action_xyz[-1, 1]),
        "action_end_z": float(action_xyz[-1, 2]),
        "action_span_x": float(span[0]),
        "action_span_y": float(span[1]),
        "action_span_z": float(span[2]),
    }
    for lag, dist in lag_distances.items():
        row[f"lag_{lag}_dist_mean"] = float(dist)
    return row


def _set_axes_equal(ax, points: np.ndarray) -> None:
    if points.size == 0:
        return
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = max(float((maxs - mins).max()) / 2.0, 1e-3)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def _iter_episode_xyz(records: list[dict], key: str):
    for record in records:
        xyz = record[key]
        yield record, xyz


def plot_xyz_3d(records: list[dict], key: str, output_path: Path, title: str) -> None:
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    all_xyz = []
    seen_sources: set[str] = set()
    for record, xyz in _iter_episode_xyz(records, key):
        source = str(record["source"])
        color = SOURCE_COLORS.get(source, "tab:gray")
        label = source if source not in seen_sources else None
        seen_sources.add(source)
        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], color=color, alpha=0.72, linewidth=1.4, label=label)
        ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2], color=color, marker="s", s=35)
        ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2], color=color, marker="x", s=45)
        all_xyz.append(xyz)
    if all_xyz:
        _set_axes_equal(ax, np.concatenate(all_xyz, axis=0))
    ax.set_title(title)
    ax.set_xlabel(AXIS_LABELS["x"])
    ax.set_ylabel(AXIS_LABELS["y"])
    ax.set_zlabel(AXIS_LABELS["z"])
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_action_projections(records: list[dict], output_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    projections = [
        (0, 1, AXIS_LABELS["x"], AXIS_LABELS["y"], "XY"),
        (0, 2, AXIS_LABELS["x"], AXIS_LABELS["z"], "XZ"),
        (1, 2, AXIS_LABELS["y"], AXIS_LABELS["z"], "YZ"),
    ]
    seen: list[set[str]] = [set(), set(), set()]
    for ax_idx, (i, j, xlabel, ylabel, name) in enumerate(projections):
        ax = axes[ax_idx]
        for record in records:
            xyz = record["action_xyz"]
            source = str(record["source"])
            color = SOURCE_COLORS.get(source, "tab:gray")
            label = source if source not in seen[ax_idx] else None
            seen[ax_idx].add(source)
            ax.plot(xyz[:, i], xyz[:, j], color=color, alpha=0.72, linewidth=1.2, label=label)
            ax.scatter(xyz[0, i], xyz[0, j], color=color, marker="s", s=24)
            ax.scatter(xyz[-1, i], xyz[-1, j], color=color, marker="x", s=30)
        ax.set_title(name)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.axis("equal")
        ax.legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_residuals(records: list[dict], output_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    seen_line: set[str] = set()
    residuals_by_source: dict[str, list[np.ndarray]] = {}
    for record in records:
        residual_norm = np.linalg.norm(record["action_xyz"] - record["state_xyz"], axis=1)
        source = str(record["source"])
        color = SOURCE_COLORS.get(source, "tab:gray")
        progress = np.linspace(0.0, 1.0, len(residual_norm))
        label = source if source not in seen_line else None
        seen_line.add(source)
        axes[0].plot(progress, residual_norm, color=color, alpha=0.55, linewidth=1.1, label=label)
        residuals_by_source.setdefault(source, []).append(residual_norm)

    axes[0].set_title("||action_xyz[t] - state_xyz[t]|| over episode")
    axes[0].set_xlabel("normalized episode time")
    axes[0].set_ylabel("distance")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    for source, values in sorted(residuals_by_source.items()):
        color = SOURCE_COLORS.get(source, "tab:gray")
        all_values = np.concatenate(values)
        axes[1].hist(all_values, bins=40, alpha=0.55, color=color, label=source)
    axes[1].set_title("residual distance histogram")
    axes[1].set_xlabel("distance")
    axes[1].set_ylabel("frame count")
    axes[1].legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def collect_records(
    dataset_root: Path,
    manifest: pd.DataFrame,
    hand: str,
    lags: list[int],
) -> tuple[list[dict], pd.DataFrame]:
    chunks_size = load_chunks_size(dataset_root)
    hand_slice = get_hand_slice(hand)
    records = []
    summary_rows = []
    for row in manifest.to_dict("records"):
        ep_idx = int(row["episode_index"])
        state, action = read_episode_arrays(dataset_root, ep_idx, chunks_size)
        record = {
            "episode_index": ep_idx,
            "source": str(row.get("source_type", "unknown")),
            "embodiment": str(row.get("embodiment", "unknown")),
            "length": int(len(action)),
            "state_xyz": state[:, hand_slice],
            "action_xyz": action[:, hand_slice],
        }
        records.append(record)
        summary_rows.append(
            summarize_episode(
                episode_index=ep_idx,
                source=record["source"],
                embodiment=record["embodiment"],
                hand=hand,
                state_full=state,
                action_full=action,
                lags=lags,
            )
        )
    return records, pd.DataFrame(summary_rows)


def write_diagnostics(output_dir: Path, records: list[dict], summary: pd.DataFrame, hand: str, lags: list[int]) -> None:
    lines = [
        f"episodes: {len(records)}",
        f"hand: {hand}",
        f"lags: {lags}",
        "coordinates: OpenCV camera frame, x=right, y=down, z=forward",
    ]
    if not summary.empty:
        lines.append(f"source counts: {summary['source'].value_counts().to_dict()}")
        grouped = summary.groupby("source")[
            ["action_state_dist_mean", "action_step_mean", "best_lag", "best_lag_dist_mean"]
        ].mean(numeric_only=True)
        lines.append("")
        lines.append("mean summary by source:")
        lines.append(grouped.round(5).to_string())
    (output_dir / "action_trajectory_diagnostics.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", default="/data/ph2d/duzetao/ph2d_20dim_v21")
    parser.add_argument("--manifest", default="claude/ph2d_v21/ph2d_manifest.csv")
    parser.add_argument("--coarse_task", default="pick_cube")
    parser.add_argument("--sources", nargs="+", default=["human", "robot"])
    parser.add_argument("--episodes_per_source", type=int, default=8)
    parser.add_argument("--hand", choices=sorted(HAND_SLICES), default="right")
    parser.add_argument("--lags", type=int, nargs="+", default=[0, 1, 2, 5, 10, 20, 30, 50])
    parser.add_argument("--output_dir", default="outputs/ph2d_pick_cube_v21/action_3d_check")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    selected = select_episodes(
        manifest,
        coarse_task=args.coarse_task,
        sources=list(args.sources),
        episodes_per_source=args.episodes_per_source,
    )
    if selected.empty:
        raise ValueError("No episodes selected. Check --manifest, --coarse_task, and --sources.")

    logger.info("Selected episodes: %s", selected[["episode_index", "source_type", "length"]].to_dict("records"))
    selected.to_csv(output_dir / "selected_episodes.csv", index=False)

    records, summary = collect_records(dataset_root, selected, args.hand, list(args.lags))
    summary.to_csv(output_dir / "action_trajectory_summary.csv", index=False)

    title_suffix = f"{args.coarse_task}, {args.hand} hand xyz"
    plot_xyz_3d(records, "action_xyz", output_dir / "action_xyz_3d_by_source.png", f"Action trajectories ({title_suffix})")
    plot_xyz_3d(records, "state_xyz", output_dir / "state_xyz_3d_by_source.png", f"State trajectories ({title_suffix})")
    plot_action_projections(records, output_dir / "action_xyz_projections.png", f"Action projections ({title_suffix})")
    plot_residuals(records, output_dir / "action_minus_state_xyz.png", f"Action-state residuals ({title_suffix})")
    write_diagnostics(output_dir, records, summary, args.hand, list(args.lags))
    logger.info("Saved PH2D action diagnostics to %s", output_dir)


if __name__ == "__main__":
    main()
