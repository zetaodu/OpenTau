#!/usr/bin/env python3
"""Create a static per-episode action diagnostic report for PH2D pick cube.

The report is meant for visual sanity checks of:
- absolute right-hand action trajectories,
- ee_delta action reconstruction,
- time alignment against manually labeled subtasks,
- and human/robot differences within the same task slice.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATASET_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_pick_cube_manual_subtask_response_ee_delta_action_stats")
DEFAULT_SUBTASK_JSONL = Path("/data/subtask.jsonl")
DEFAULT_OUTPUT_DIR = Path("/data/OpenTau/outputs/ph2d_manual_label/pick_cube/action_diagnostics")

RIGHT_HAND = {
    "xyz": slice(10, 13),
    "rot6d": slice(13, 19),
    "gripper": 19,
}

SUBTASK_COLORS = {
    "unlabeled": "#9aa0a6",
    "approach the cube": "#4e79a7",
    "pick up the cube": "#f28e2b",
    "move the cube to the bin": "#59a14f",
    "put the cube in the bin": "#e15759",
}

SERIES_COLORS = {
    "state": "#7f8c8d",
    "action": "#d62728",
    "delta": "#1f77b4",
}


@dataclass(frozen=True)
class EpisodeRecord:
    episode_index: int
    source: str
    prompt: str
    response: str
    length: int
    segments: list[dict[str, Any]]
    spans: list[tuple[int, int, str]]
    state: np.ndarray
    action: np.ndarray
    delta: np.ndarray
    delta_xyz_recon_error: float
    delta_rot_recon_error_deg: float
    action_state_xyz_dist_mean: float
    action_state_xyz_dist_p95: float
    action_state_xyz_dist_max: float
    delta_xyz_norm_mean: float
    delta_rot_angle_deg_mean: float
    delta_rot_angle_deg_p95: float
    delta_rot_angle_deg_max: float
    best_lag: int
    best_lag_dist_mean: float
    lag_distances: dict[int, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--subtask_jsonl", type=Path, default=DEFAULT_SUBTASK_JSONL)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hand", choices=["left", "right"], default="right")
    parser.add_argument("--episodes", type=int, nargs="*", default=None)
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--lags", type=int, nargs="+", default=[0, 1, 2, 5, 10, 20, 30, 50])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_dataset_info(dataset_root: Path) -> dict[str, Any]:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(info_path)
    return json.loads(info_path.read_text())


def load_subtask_annotations(subtask_jsonl: Path) -> dict[int, dict[str, Any]]:
    if not subtask_jsonl.is_file():
        raise FileNotFoundError(subtask_jsonl)
    out: dict[int, dict[str, Any]] = {}
    for line in subtask_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ep_idx = int(row["episode_index"])
        out[ep_idx] = row
    return out


def resolve_parquet_path(dataset_root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size", 10000))
    chunk_index = episode_index // chunks_size
    template = info.get("data_path", "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet")
    fmt = defaultdict(
        lambda: chunk_index,
        {
            "chunk_index": chunk_index,
            "episode_index": episode_index,
            "episode_chunk": chunk_index,
        },
    )
    candidates = [template.format_map(fmt)]
    if "{episode_chunk" in template and "{chunk_index" not in template:
        candidates.append(template.format_map(defaultdict(lambda: chunk_index, {"episode_chunk": chunk_index, "episode_index": episode_index})))
    for rel in candidates:
        path = dataset_root / rel
        if path.is_file():
            return path
    return dataset_root / candidates[0]


def rotation_6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float64)
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]
    a1_norm = np.linalg.norm(a1, axis=-1, keepdims=True).clip(min=1e-8)
    b1 = a1 / a1_norm
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True).clip(min=1e-8)
    b2 = b2 / b2_norm
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


def matrix_to_rotation_6d_np(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def get_hand_info(hand: str) -> dict[str, slice | int]:
    if hand == "left":
        return {"xyz": slice(0, 3), "rot6d": slice(3, 9), "gripper": 9}
    if hand == "right":
        return RIGHT_HAND
    raise ValueError(f"Unknown hand={hand!r}")


def build_segment_spans(segments: list[dict[str, Any]], episode_length: int) -> list[tuple[int, int, str]]:
    if episode_length <= 0:
        return []
    dedup: dict[int, str] = {}
    for seg in sorted(segments, key=lambda s: int(s["start"])):
        start = max(0, min(episode_length, int(seg["start"])))
        dedup[start] = str(seg["subtask"])
    if not dedup:
        return [(0, episode_length, "unlabeled")]

    starts = sorted(dedup)
    spans: list[tuple[int, int, str]] = []
    first_start = starts[0]
    if first_start > 0:
        spans.append((0, first_start, "unlabeled"))
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else episode_length
        end = max(start, min(episode_length, end))
        if end > start:
            spans.append((start, end, dedup[start]))
    return spans


def shade_spans(ax: plt.Axes, spans: list[tuple[int, int, str]], alpha: float = 0.08) -> None:
    for start, end, label in spans:
        color = SUBTASK_COLORS.get(label, SUBTASK_COLORS["unlabeled"])
        ax.axvspan(start, end, color=color, alpha=alpha, lw=0)


def plot_3d_trajectory(ax: plt.Axes, xyz: np.ndarray, spans: list[tuple[int, int, str]], title: str) -> None:
    seen: set[str] = set()
    for start, end, label in spans:
        if end <= start:
            continue
        segment = xyz[start:end]
        if segment.size == 0:
            continue
        color = SUBTASK_COLORS.get(label, SUBTASK_COLORS["unlabeled"])
        label_text = label if label not in seen else None
        seen.add(label)
        ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], color=color, linewidth=1.5, alpha=0.9, label=label_text)
        ax.scatter(segment[0, 0], segment[0, 1], segment[0, 2], color=color, s=26, marker="s")
        ax.scatter(segment[-1, 0], segment[-1, 1], segment[-1, 2], color=color, s=28, marker="x")

    if xyz.size:
        mins = xyz.min(axis=0)
        maxs = xyz.max(axis=0)
        center = (mins + maxs) / 2.0
        radius = max(float((maxs - mins).max()) / 2.0, 1e-3)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_title(title)
    ax.set_xlabel("x right")
    ax.set_ylabel("y down")
    ax.set_zlabel("z forward")
    ax.legend(loc="best", fontsize=8)


def compute_hand_ee_delta(state: np.ndarray, action: np.ndarray, hand: str = "right") -> np.ndarray:
    info = get_hand_info(hand)
    state = np.asarray(state, dtype=np.float64)
    action = np.asarray(action, dtype=np.float64)
    s_xyz = state[..., info["xyz"]]
    a_xyz = action[..., info["xyz"]]
    s_rot = rotation_6d_to_matrix_np(state[..., info["rot6d"]])
    a_rot = rotation_6d_to_matrix_np(action[..., info["rot6d"]])
    delta_xyz = a_xyz - s_xyz
    delta_rot = np.swapaxes(s_rot, -1, -2) @ a_rot
    delta_rot6d = matrix_to_rotation_6d_np(delta_rot)
    gripper = action[..., info["gripper"]][..., None]
    return np.concatenate([delta_xyz, delta_rot6d, gripper], axis=-1)


def reconstruct_hand_action_from_delta(state: np.ndarray, delta: np.ndarray, hand: str = "right") -> np.ndarray:
    info = get_hand_info(hand)
    state = np.asarray(state, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    s_xyz = state[..., info["xyz"]]
    s_rot = rotation_6d_to_matrix_np(state[..., info["rot6d"]])
    d_xyz = delta[..., :3]
    d_rot = rotation_6d_to_matrix_np(delta[..., 3:9])
    a_xyz = s_xyz + d_xyz
    a_rot = s_rot @ d_rot
    a_rot6d = matrix_to_rotation_6d_np(a_rot)
    gripper = delta[..., 9:10]
    return np.concatenate([a_xyz, a_rot6d, gripper], axis=-1)


def rotation_delta_angle_deg(state_rot6d: np.ndarray, action_rot6d: np.ndarray) -> np.ndarray:
    s_rot = rotation_6d_to_matrix_np(state_rot6d)
    a_rot = rotation_6d_to_matrix_np(action_rot6d)
    delta_rot = np.swapaxes(s_rot, -1, -2) @ a_rot
    trace = np.trace(delta_rot, axis1=-2, axis2=-1)
    cos_theta = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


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
    prompt: str,
    response: str,
    segments: list[dict[str, Any]],
    state: np.ndarray,
    action: np.ndarray,
    spans: list[tuple[int, int, str]],
    hand: str,
    lags: list[int],
) -> EpisodeRecord:
    info = get_hand_info(hand)
    state_xyz = state[:, info["xyz"]]
    action_xyz = action[:, info["xyz"]]
    state_rot6d = state[:, info["rot6d"]]
    action_rot6d = action[:, info["rot6d"]]
    delta = compute_hand_ee_delta(state, action, hand=hand)
    recon = reconstruct_hand_action_from_delta(state, delta, hand=hand)

    xyz_recon_error = np.linalg.norm(recon[:, :3] - action_xyz, axis=1)
    rot_recon_error_deg = rotation_delta_angle_deg(recon[:, 3:9], action_rot6d)
    delta_xyz = delta[:, :3]
    delta_xyz_norm = np.linalg.norm(delta_xyz, axis=1)
    delta_rot_angle_deg = rotation_delta_angle_deg(state_rot6d, action_rot6d)
    action_state_xyz_dist = np.linalg.norm(action_xyz - state_xyz, axis=1)
    lag_distances = compute_lag_distances(state_xyz, action_xyz, lags)
    valid_lags = [(lag, dist) for lag, dist in lag_distances.items() if np.isfinite(dist)]
    best_lag, best_lag_dist = min(valid_lags, key=lambda item: item[1]) if valid_lags else (-1, float("nan"))

    return EpisodeRecord(
        episode_index=episode_index,
        source=source,
        prompt=prompt,
        response=response,
        length=int(len(action)),
        segments=segments,
        spans=spans,
        state=state,
        action=action,
        delta=delta,
        delta_xyz_recon_error=float(xyz_recon_error.mean()),
        delta_rot_recon_error_deg=float(rot_recon_error_deg.mean()),
        action_state_xyz_dist_mean=float(action_state_xyz_dist.mean()),
        action_state_xyz_dist_p95=float(np.percentile(action_state_xyz_dist, 95)),
        action_state_xyz_dist_max=float(action_state_xyz_dist.max()),
        delta_xyz_norm_mean=float(delta_xyz_norm.mean()),
        delta_rot_angle_deg_mean=float(delta_rot_angle_deg.mean()),
        delta_rot_angle_deg_p95=float(np.percentile(delta_rot_angle_deg, 95)),
        delta_rot_angle_deg_max=float(delta_rot_angle_deg.max()),
        best_lag=int(best_lag),
        best_lag_dist_mean=float(best_lag_dist),
        lag_distances={int(k): float(v) for k, v in lag_distances.items()},
    )


def episode_to_row(record: EpisodeRecord) -> dict[str, Any]:
    row = {
        "episode_index": record.episode_index,
        "source": record.source,
        "prompt": record.prompt,
        "response": record.response,
        "length": record.length,
        "action_state_xyz_dist_mean": record.action_state_xyz_dist_mean,
        "action_state_xyz_dist_p95": record.action_state_xyz_dist_p95,
        "action_state_xyz_dist_max": record.action_state_xyz_dist_max,
        "delta_xyz_norm_mean": record.delta_xyz_norm_mean,
        "delta_rot_angle_deg_mean": record.delta_rot_angle_deg_mean,
        "delta_rot_angle_deg_p95": record.delta_rot_angle_deg_p95,
        "delta_rot_angle_deg_max": record.delta_rot_angle_deg_max,
        "delta_xyz_recon_error_mean": record.delta_xyz_recon_error,
        "delta_rot_recon_error_deg_mean": record.delta_rot_recon_error_deg,
        "best_lag": record.best_lag,
        "best_lag_dist_mean": record.best_lag_dist_mean,
    }
    for lag, dist in record.lag_distances.items():
        row[f"lag_{lag}_dist_mean"] = dist
    return row


def plot_state_action_3d(record: EpisodeRecord, output_path: Path, hand: str) -> None:
    info = get_hand_info(hand)
    state_xyz = record.state[:, info["xyz"]]
    action_xyz = record.action[:, info["xyz"]]
    fig = plt.figure(figsize=(14, 6))
    ax_state = fig.add_subplot(1, 2, 1, projection="3d")
    ax_action = fig.add_subplot(1, 2, 2, projection="3d")
    plot_3d_trajectory(ax_state, state_xyz, record.spans, "state right-hand xyz")
    plot_3d_trajectory(ax_action, action_xyz, record.spans, "action right-hand xyz")
    fig.suptitle(f"Episode {record.episode_index} ({record.source})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_state_action_timeseries(record: EpisodeRecord, output_path: Path, hand: str) -> None:
    info = get_hand_info(hand)
    state_xyz = record.state[:, info["xyz"]]
    action_xyz = record.action[:, info["xyz"]]
    frames = np.arange(record.length)
    labels = ["x", "y", "z"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for dim_idx, ax in enumerate(axes):
        shade_spans(ax, record.spans, alpha=0.08)
        ax.plot(frames, state_xyz[:, dim_idx], color=SERIES_COLORS["state"], linewidth=1.2, label="state")
        ax.plot(frames, action_xyz[:, dim_idx], color=SERIES_COLORS["action"], linewidth=1.2, label="action")
        ax.set_ylabel(labels[dim_idx])
        ax.grid(alpha=0.25)
    axes[0].legend(loc="best")
    axes[-1].set_xlabel("frame index")
    fig.suptitle(f"Episode {record.episode_index} state vs action ({record.source})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_delta_report(record: EpisodeRecord, output_path: Path, hand: str) -> None:
    info = get_hand_info(hand)
    delta_xyz = record.delta[:, :3]
    delta_rot_angle_deg = rotation_delta_angle_deg(record.state[:, info["rot6d"]], record.action[:, info["rot6d"]])
    delta_xyz_norm = np.linalg.norm(delta_xyz, axis=1)
    gripper = record.action[:, info["gripper"]]
    frames = np.arange(record.length)

    fig = plt.figure(figsize=(16, 10))
    ax_3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_xyz = fig.add_subplot(2, 2, 2)
    ax_rot = fig.add_subplot(2, 2, 3)
    ax_gripper = fig.add_subplot(2, 2, 4)

    plot_3d_trajectory(ax_3d, delta_xyz, record.spans, "right-hand delta xyz")

    shade_spans(ax_xyz, record.spans, alpha=0.08)
    for idx, label in enumerate(["x", "y", "z"]):
        ax_xyz.plot(frames, delta_xyz[:, idx], linewidth=1.2, label=label)
    ax_xyz.plot(frames, delta_xyz_norm, color="#000000", linewidth=1.0, alpha=0.75, label="||delta_xyz||")
    ax_xyz.set_title("delta xyz over time")
    ax_xyz.set_xlabel("frame index")
    ax_xyz.set_ylabel("delta")
    ax_xyz.grid(alpha=0.25)
    ax_xyz.legend(loc="best", fontsize=8)

    shade_spans(ax_rot, record.spans, alpha=0.08)
    ax_rot.plot(frames, delta_rot_angle_deg, color="#9467bd", linewidth=1.2, label="rotation angle")
    ax_rot.set_title("delta rotation angle")
    ax_rot.set_xlabel("frame index")
    ax_rot.set_ylabel("deg")
    ax_rot.grid(alpha=0.25)
    ax_rot.legend(loc="best")

    shade_spans(ax_gripper, record.spans, alpha=0.08)
    ax_gripper.plot(frames, gripper, color="#2ca02c", linewidth=1.2, label="gripper")
    ax_gripper.set_title("right gripper")
    ax_gripper.set_xlabel("frame index")
    ax_gripper.set_ylabel("value")
    ax_gripper.grid(alpha=0.25)
    ax_gripper.legend(loc="best")

    fig.suptitle(f"Episode {record.episode_index} delta report ({record.source})")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def render_episode_report(record: EpisodeRecord, episode_dir: Path, hand: str) -> None:
    episode_dir.mkdir(parents=True, exist_ok=True)
    plot_state_action_3d(record, episode_dir / "state_action_3d.png", hand)
    plot_state_action_timeseries(record, episode_dir / "state_action_timeseries.png", hand)
    plot_delta_report(record, episode_dir / "delta_report.png", hand)


def load_episode_dataframe(dataset_root: Path, parquet_path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(
            parquet_path,
            columns=[
                "observation.state",
                "action",
                "prompt",
                "response",
                "robot_type",
                "source_type",
                "embodiment",
                "coarse_task",
            ],
        )
    except Exception:
        return pd.read_parquet(parquet_path)


def read_episode_arrays(dataset_root: Path, info: dict[str, Any], episode_index: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    parquet_path = resolve_parquet_path(dataset_root, info, episode_index)
    if not parquet_path.is_file():
        raise FileNotFoundError(parquet_path)
    df = load_episode_dataframe(dataset_root, parquet_path)
    if "observation.state" not in df.columns or "action" not in df.columns:
        raise KeyError(f"Required columns not found in {parquet_path}")
    state = np.stack(df["observation.state"].to_numpy()).astype(np.float64)
    action = np.stack(df["action"].to_numpy()).astype(np.float64)
    return df, state, action


def load_annotations_by_episode(subtask_jsonl: Path) -> dict[int, dict[str, Any]]:
    annotations = load_subtask_annotations(subtask_jsonl)
    return annotations


def select_episode_indices(
    annotations: dict[int, dict[str, Any]],
    episodes: list[int] | None,
    max_episodes: int | None,
) -> list[int]:
    episode_indices = sorted(annotations)
    if episodes:
        allowed = set(int(ep) for ep in episodes)
        episode_indices = [ep for ep in episode_indices if ep in allowed]
    if max_episodes is not None:
        episode_indices = episode_indices[:max_episodes]
    return episode_indices


def write_summary_html(output_dir: Path, records: list[EpisodeRecord], summary_df: pd.DataFrame) -> None:
    rows_html = []
    for record in records:
        episode_dir = Path("episodes") / f"episode_{record.episode_index:06d}"
        prompt_html = html.escape(record.prompt).replace("\n", "<br>")
        response_html = html.escape(record.response).replace("\n", "<br>")
        spans_rows = "".join(
            f"<tr><td>{start}</td><td>{end}</td><td>{html.escape(label)}</td></tr>"
            for start, end, label in record.spans
        )
        stats_rows = "".join(
            f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
            for k, v in episode_to_row(record).items()
            if k not in {"prompt", "response", "episode_index", "source", "length"}
        )
        row_html = f"""
<details class="episode-card" id="episode-{record.episode_index}">
  <summary>Episode {record.episode_index} | {html.escape(record.source)} | length={record.length} | best_lag={record.best_lag}</summary>
  <div class="card-body">
    <div class="meta-grid">
      <div><strong>Source</strong><br>{html.escape(record.source)}</div>
      <div><strong>Length</strong><br>{record.length}</div>
      <div><strong>Best lag</strong><br>{record.best_lag} (mean dist {record.best_lag_dist_mean:.5f})</div>
      <div><strong>Action-state xyz mean</strong><br>{record.action_state_xyz_dist_mean:.5f}</div>
      <div><strong>Delta rot mean (deg)</strong><br>{record.delta_rot_angle_deg_mean:.5f}</div>
      <div><strong>Recon error xyz mean</strong><br>{record.delta_xyz_recon_error:.6f}</div>
      <div class="wide"><strong>Prompt</strong><br><div class="wrap-text">{prompt_html}</div></div>
      <div class="wide"><strong>Response</strong><br><div class="wrap-text">{response_html}</div></div>
    </div>
    <div class="img-grid">
      <figure><img src="{episode_dir.as_posix()}/state_action_3d.png" alt="state and action 3d"><figcaption>state / action 3D</figcaption></figure>
      <figure><img src="{episode_dir.as_posix()}/state_action_timeseries.png" alt="state and action timeseries"><figcaption>state / action over time</figcaption></figure>
      <figure><img src="{episode_dir.as_posix()}/delta_report.png" alt="delta report"><figcaption>delta report</figcaption></figure>
    </div>
    <details>
      <summary>Subtask spans</summary>
      <table class="summary-table">
        <thead><tr><th>start</th><th>end</th><th>subtask</th></tr></thead>
        <tbody>{spans_rows}</tbody>
      </table>
    </details>
    <details>
      <summary>Metrics</summary>
      <table class="summary-table">
        <tbody>{stats_rows}</tbody>
      </table>
    </details>
  </div>
</details>
"""
        rows_html.append(row_html)

    counts = summary_df["source"].value_counts().to_dict() if not summary_df.empty else {}
    html_text = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Pick Cube Action Diagnostics</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      margin: 24px;
      color: #202124;
      background: #f7f7f7;
    }}
    header {{
      position: sticky;
      top: 0;
      background: #f7f7f7;
      padding: 8px 0 12px;
      z-index: 2;
      border-bottom: 1px solid #ddd;
    }}
    .summary-table {{
      border-collapse: collapse;
      width: 100%;
      background: #fff;
    }}
    .summary-table th, .summary-table td {{
      border: 1px solid #ddd;
      padding: 6px 8px;
      text-align: left;
      vertical-align: top;
    }}
    .summary-table th {{
      background: #f1f3f4;
      white-space: nowrap;
    }}
    .episode-card {{
      background: #fff;
      border: 1px solid #d9d9d9;
      border-radius: 8px;
      margin: 18px 0;
      padding: 12px 14px;
    }}
    .episode-card > summary {{
      cursor: pointer;
      font-weight: 700;
      font-size: 15px;
      margin-bottom: 8px;
    }}
    .card-body {{
      padding-top: 12px;
    }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(180px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .meta-grid .wide {{
      grid-column: 1 / -1;
    }}
    .wrap-text {{
      white-space: pre-wrap;
      line-height: 1.35;
    }}
    .img-grid {{
      display: grid;
      grid-template-columns: repeat(1, minmax(0, 1fr));
      gap: 14px;
      margin: 12px 0;
    }}
    figure {{
      margin: 0;
      background: #fafafa;
      border: 1px solid #eee;
      border-radius: 6px;
      padding: 8px;
    }}
    figure img {{
      width: 100%;
      display: block;
      border-radius: 4px;
    }}
    figcaption {{
      font-size: 12px;
      color: #666;
      margin-top: 6px;
    }}
    .counts {{
      color: #555;
      margin: 6px 0 0;
    }}
  </style>
</head>
<body>
<header>
  <h1>Pick Cube Action Diagnostics</h1>
  <div class="counts">Episodes: {len(records)} | Source counts: {html.escape(str(counts))}</div>
</header>
<main>
{''.join(rows_html)}
</main>
</body>
</html>
"""
    (output_dir / "index.html").write_text(html_text)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    info = load_dataset_info(args.dataset_root)
    annotations = load_annotations_by_episode(args.subtask_jsonl)
    episode_indices = select_episode_indices(annotations, args.episodes, args.max_episodes)
    if not episode_indices:
        raise ValueError("No episodes selected. Check --subtask_jsonl, --episodes, or --max_episodes.")

    records: list[EpisodeRecord] = []
    summary_rows: list[dict[str, Any]] = []

    for ep_idx in episode_indices:
        annotation = annotations[ep_idx]
        df, state, action = read_episode_arrays(args.dataset_root, info, ep_idx)
        source = str(annotation.get("source", df.iloc[0].get("robot_type", "unknown") if len(df) else "unknown"))
        prompt = str(df.iloc[0].get("prompt", "")) if len(df) else ""
        response = str(df.iloc[0].get("response", "")) if len(df) else ""
        segments = list(annotation.get("segments", []))
        spans = build_segment_spans(segments, len(df))
        record = summarize_episode(
            episode_index=ep_idx,
            source=source,
            prompt=prompt,
            response=response,
            segments=segments,
            state=state,
            action=action,
            spans=spans,
            hand=args.hand,
            lags=list(args.lags),
        )
        records.append(record)
        summary_rows.append(episode_to_row(record))

        episode_dir = output_dir / "episodes" / f"episode_{ep_idx:06d}"
        logger.info("Rendering episode %d (%s) -> %s", ep_idx, source, episode_dir)
        render_episode_report(record, episode_dir, args.hand)

    summary_df = pd.DataFrame(summary_rows).sort_values(["source", "episode_index"]).reset_index(drop=True)
    summary_df.to_csv(output_dir / "episode_summary.csv", index=False)
    (output_dir / "report_manifest.json").write_text(
        json.dumps(
            {
                "dataset_root": str(args.dataset_root),
                "subtask_jsonl": str(args.subtask_jsonl),
                "hand": args.hand,
                "episodes": episode_indices,
                "rows": summary_rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    write_summary_html(output_dir, records, summary_df)
    logger.info("Saved action diagnostics to %s", output_dir)


if __name__ == "__main__":
    main()
