#!/usr/bin/env python3
"""Build a PH2D v2.1 dataset with human episodes temporally aligned to robot episodes.

This is a post-processing step over an already-converted LeRobot v2.1 PH2D
dataset. It keeps robot episodes unchanged, aligns human action trajectories to
same-coarse-task robot length distribution, uses nearest real source frames for
human videos, and rebuilds both human and robot states from previous actions.

The parquet action/state values remain absolute poses. Delta-action training
should still use ``prepare_delta_action_stats.py`` after this script so the
normalization stats match PI05's runtime delta conversion.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


DEFAULT_SRC_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_pa_v21")
DEFAULT_DST_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10")
DEFAULT_MANIFEST = Path("/data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv")
DEFAULT_COARSE_TASKS = ["pick_cube", "pick_dynamixel_box", "pick_soda_can_or_bottle", "pour_chocolate"]
VECTOR_FEATURES = {"observation.state", "action"}
ALIGNMENT_FEATURES = {
    "alignment.source_episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "alignment.source_frame_float": {"dtype": "float32", "shape": [1], "names": None},
    "alignment.source_frame_nearest": {"dtype": "int64", "shape": [1], "names": None},
    "alignment.has_real_image_start": {"dtype": "bool", "shape": [1], "names": None},
    "alignment.target_length": {"dtype": "int64", "shape": [1], "names": None},
    "alignment.target_robot_episode": {"dtype": "int64", "shape": [1], "names": None},
    "alignment.method": {"dtype": "string", "shape": [1], "names": None},
}


@dataclass(frozen=True)
class EpisodeRecord:
    episode_index: int
    source_type: str
    coarse_task: str
    length: int
    task_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--dst-root", type=Path, default=DEFAULT_DST_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--coarse-tasks", nargs="*", default=DEFAULT_COARSE_TASKS)
    parser.add_argument("--method", choices=["mvm10", "mvm20", "rj5c", "linear"], default="mvm10")
    parser.add_argument(
        "--template-mode",
        choices=["nearest_length", "sample"],
        default="nearest_length",
        help="How to choose the robot episode length/template for each human episode.",
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-stretch", type=float, default=4.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-videos", action="store_true", help="Only write parquet/meta; useful for fast tests.")
    parser.add_argument("--copy-robot-videos", action="store_true", help="Copy robot videos instead of hard-linking.")
    parser.add_argument("--video-backend", default="pyav")
    parser.add_argument("--video-codec", default="libx264")
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--limit-episodes", type=int, default=None, help="Debug only: process first N selected episodes.")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_manifest(path: Path, coarse_tasks: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"episode_index", "coarse_task", "source_type", "length"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} missing columns: {sorted(missing)}")
    df = df[df["coarse_task"].isin(coarse_tasks)].copy()
    if df.empty:
        raise ValueError(f"No selected episodes for coarse_tasks={coarse_tasks}")
    return df


def episode_parquet_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk_index = episode_index // chunks_size
    expected = root / info["data_path"].format(
        episode_chunk=chunk_index,
        chunk_index=chunk_index,
        episode_index=episode_index,
    )
    if expected.exists() or not (root / "data").exists():
        return expected
    matches = sorted((root / "data").glob(f"chunk-*/episode_{episode_index:06d}.parquet"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileExistsError(f"Multiple parquet files found for episode {episode_index}: {matches}")
    return expected


def episode_video_path(root: Path, info: dict[str, Any], episode_index: int, video_key: str) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk_index = episode_index // chunks_size
    expected = root / info["video_path"].format(
        episode_chunk=chunk_index,
        chunk_index=chunk_index,
        episode_index=episode_index,
        video_key=video_key,
    )
    if expected.exists() or not (root / "videos").exists():
        return expected
    matches = sorted((root / "videos").glob(f"chunk-*/{video_key}/episode_{episode_index:06d}.mp4"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileExistsError(f"Multiple video files found for episode {episode_index}, {video_key}: {matches}")
    return expected


def output_episode_parquet_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk_index = episode_index // chunks_size
    return root / info["data_path"].format(
        episode_chunk=chunk_index,
        chunk_index=chunk_index,
        episode_index=episode_index,
    )


def output_episode_video_path(root: Path, info: dict[str, Any], episode_index: int, video_key: str) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk_index = episode_index // chunks_size
    return root / info["video_path"].format(
        episode_chunk=chunk_index,
        chunk_index=chunk_index,
        episode_index=episode_index,
        video_key=video_key,
    )


def vector_column(df: pd.DataFrame, key: str) -> np.ndarray:
    return np.stack([np.asarray(value, dtype=np.float32) for value in df[key].to_numpy()], axis=0)


def linear_resample_array(values: np.ndarray, target_len: int, source_frame_float: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values)
    if len(values) == 0:
        raise ValueError("Cannot resample an empty array")
    if target_len <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}")
    if len(values) == 1:
        return np.repeat(values, target_len, axis=0).astype(values.dtype, copy=False)

    if source_frame_float is None:
        source_frame_float = np.linspace(0.0, len(values) - 1, target_len, dtype=np.float64)
    source_frame_float = np.asarray(source_frame_float, dtype=np.float64)
    flat = values.reshape(len(values), -1).astype(np.float64)
    x = np.arange(len(values), dtype=np.float64)
    out = np.stack([np.interp(source_frame_float, x, flat[:, dim]) for dim in range(flat.shape[1])], axis=-1)
    return out.reshape((len(source_frame_float), *values.shape[1:])).astype(values.dtype, copy=False)


def rotation_6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float64)
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-12)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def slerp_rot6d_sequence(rot6d_values: np.ndarray, source_frame_float: np.ndarray) -> np.ndarray:
    """Interpolate a rot6d trajectory through SO(3) and return rot6d values."""
    from scipy.spatial.transform import Rotation, Slerp

    rot6d_values = np.asarray(rot6d_values, dtype=np.float64)
    source_frame_float = np.asarray(source_frame_float, dtype=np.float64)
    rot6d_values = repair_rot6d_sequence(rot6d_values)
    if len(rot6d_values) == 1:
        return np.repeat(rot6d_values, len(source_frame_float), axis=0)

    key_times = np.arange(len(rot6d_values), dtype=np.float64)
    rotations = Rotation.from_matrix(rotation_6d_to_matrix(rot6d_values))
    slerp = Slerp(key_times, rotations)
    clipped = np.clip(source_frame_float, key_times[0], key_times[-1])
    return matrix_to_rotation_6d(slerp(clipped).as_matrix())


def repair_rot6d_sequence(rot6d_values: np.ndarray) -> np.ndarray:
    """Replace invalid rot6d entries before SO(3) interpolation.

    PH2D inactive hands should normally be encoded with identity rot6d, but this
    guard keeps the converter robust to all-zero legacy slices. Invalid entries
    are filled from the nearest valid neighbor; if none exist, the entire
    sequence becomes identity.
    """
    rot6d_values = np.asarray(rot6d_values, dtype=np.float64).copy()
    if rot6d_values.ndim != 2 or rot6d_values.shape[1] != 6:
        raise ValueError(f"Expected rot6d array with shape (T, 6), got {rot6d_values.shape}")

    norm1 = np.linalg.norm(rot6d_values[:, 0:3], axis=1)
    norm2 = np.linalg.norm(rot6d_values[:, 3:6], axis=1)
    finite = np.isfinite(rot6d_values).all(axis=1)
    valid = finite & (norm1 > 1e-8) & (norm2 > 1e-8)
    identity = matrix_to_rotation_6d(np.eye(3, dtype=np.float64))
    if not np.any(valid):
        return np.repeat(identity[None, :], len(rot6d_values), axis=0)

    valid_idx = np.flatnonzero(valid)
    for idx in np.flatnonzero(~valid):
        nearest = valid_idx[np.argmin(np.abs(valid_idx - idx))]
        rot6d_values[idx] = rot6d_values[nearest]
    return rot6d_values


def resample_actions_with_pose_slerp(
    actions: np.ndarray,
    source_frame_float: np.ndarray,
    *,
    pose_slices: tuple[tuple[int, int], ...] = ((0, 9), (10, 19)),
) -> np.ndarray:
    """Resample actions, using linear interpolation for scalars/xyz and SLERP for rot6d pose slices."""
    actions = np.asarray(actions, dtype=np.float32)
    source_frame_float = np.asarray(source_frame_float, dtype=np.float32)
    out = linear_resample_array(actions, len(source_frame_float), source_frame_float).astype(np.float32)
    for start, end in pose_slices:
        if end > actions.shape[-1]:
            continue
        out[:, start + 3 : end] = slerp_rot6d_sequence(
            actions[:, start + 3 : end],
            source_frame_float,
        ).astype(np.float32)
    return out


def previous_action_states(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions)
    states = actions.copy()
    if len(states) > 1:
        states[1:] = actions[:-1]
    return states


def first_use_mask_from_nearest_indices(nearest: np.ndarray) -> np.ndarray:
    seen: set[int] = set()
    mask = np.zeros(len(nearest), dtype=bool)
    for idx, value in enumerate(nearest.astype(np.int64).tolist()):
        if value not in seen:
            mask[idx] = True
            seen.add(value)
    return mask


def normalize_xyz_for_alignment(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) == 0:
        return xyz
    centered = xyz - xyz[0]
    steps = np.linalg.norm(np.diff(centered, axis=0), axis=1)
    path_length = float(np.sum(steps))
    if path_length > 1e-8:
        centered = centered / path_length
    return centered


def active_xyz_from_action(actions: np.ndarray, hand_mode: str) -> np.ndarray:
    if hand_mode == "left_only":
        return actions[:, 0:3]
    if hand_mode == "right_only":
        return actions[:, 10:13]
    if hand_mode == "bimanual":
        return np.concatenate([actions[:, 0:3], actions[:, 10:13]], axis=1)
    # Most PH2D manipulation records with missing metadata still keep right hand
    # active for pick-place tasks, so use both hands only as a conservative fallback.
    return np.concatenate([actions[:, 0:3], actions[:, 10:13]], axis=1)


def step_pattern(method: str):
    try:
        from dtw import mvmStepPattern, rabinerJuangStepPattern
    except ImportError as exc:
        raise ImportError("dtw-python is required for DTW alignment. Install with `uv pip install dtw-python`.") from exc

    if method == "mvm10":
        return mvmStepPattern(10)
    if method == "mvm20":
        return mvmStepPattern(20)
    if method == "rj5c":
        return rabinerJuangStepPattern(5, "c", False)
    raise ValueError(f"Unsupported DTW method: {method}")


def source_frames_from_dtw(
    *,
    human_actions: np.ndarray,
    robot_actions: np.ndarray,
    human_hand_mode: str,
    robot_hand_mode: str,
    target_len: int,
    method: str,
) -> np.ndarray:
    if method == "linear":
        return np.linspace(0.0, len(human_actions) - 1, target_len, dtype=np.float32)

    from dtw import dtw

    human_xyz = normalize_xyz_for_alignment(active_xyz_from_action(human_actions, human_hand_mode))
    robot_xyz = normalize_xyz_for_alignment(active_xyz_from_action(robot_actions, robot_hand_mode))
    human_query = human_xyz
    robot_reference = linear_resample_array(robot_xyz.astype(np.float32), target_len=target_len).astype(np.float64)

    alignment = dtw(human_query, robot_reference, step_pattern=step_pattern(method), keep_internals=False)
    index1 = np.asarray(alignment.index1, dtype=np.float64)
    index2 = np.asarray(alignment.index2, dtype=np.float64)
    if len(index1) == 0 or len(index2) == 0:
        return np.linspace(0.0, len(human_actions) - 1, target_len, dtype=np.float32)

    source_frames = np.empty(target_len, dtype=np.float64)
    fallback = np.linspace(0.0, len(human_actions) - 1, target_len, dtype=np.float64)
    for target_idx in range(target_len):
        matches = index1[index2 == target_idx]
        if len(matches):
            source_frames[target_idx] = float(np.mean(matches))
        else:
            source_frames[target_idx] = np.nan
    valid = np.isfinite(source_frames)
    if valid.sum() >= 2:
        missing_x = np.flatnonzero(~valid)
        valid_x = np.flatnonzero(valid)
        source_frames[~valid] = np.interp(missing_x, valid_x, source_frames[valid])
    elif valid.sum() == 1:
        source_frames[~valid] = source_frames[valid][0]
    else:
        source_frames = fallback
    source_frames = np.maximum.accumulate(source_frames)
    return np.clip(source_frames, 0.0, len(human_actions) - 1).astype(np.float32)


def build_passthrough_robot_frame_table(
    source_df: pd.DataFrame,
    *,
    episode_index: int,
    global_start_index: int,
    fps: int,
) -> pd.DataFrame:
    out = pd.DataFrame(index=np.arange(len(source_df)))
    actions = vector_column(source_df, "action")
    states = previous_action_states(actions)
    out["observation.state"] = list(states.astype(np.float32))
    out["action"] = list(actions.astype(np.float32))
    out["timestamp"] = np.arange(len(source_df), dtype=np.float32) / float(fps)
    out["frame_index"] = np.arange(len(source_df), dtype=np.int64)
    out["episode_index"] = int(episode_index)
    out["index"] = np.arange(global_start_index, global_start_index + len(source_df), dtype=np.int64)
    out["task_index"] = int(source_df["task_index"].iloc[0]) if "task_index" in source_df and len(source_df) else 0
    out["alignment.source_episode_index"] = int(episode_index)
    out["alignment.source_frame_float"] = np.arange(len(source_df), dtype=np.float32)
    out["alignment.source_frame_nearest"] = np.arange(len(source_df), dtype=np.int64)
    out["alignment.has_real_image_start"] = True
    out["alignment.target_length"] = int(len(source_df))
    out["alignment.target_robot_episode"] = int(episode_index)
    out["alignment.method"] = "passthrough"
    copy_optional_columns(source_df, out, len(source_df), np.arange(len(source_df), dtype=np.int64))
    return out


def build_aligned_human_frame_table(
    source_df: pd.DataFrame,
    *,
    episode_index: int,
    global_start_index: int,
    fps: int,
    source_frame_float: np.ndarray,
    target_robot_episode: int,
    method: str,
) -> pd.DataFrame:
    source_frame_float = np.asarray(source_frame_float, dtype=np.float32)
    nearest = np.rint(source_frame_float).astype(np.int64)
    nearest = np.clip(nearest, 0, len(source_df) - 1)
    actions = resample_actions_with_pose_slerp(vector_column(source_df, "action"), source_frame_float)
    states = previous_action_states(actions)

    out = pd.DataFrame(index=np.arange(len(source_frame_float)))
    out["observation.state"] = list(states.astype(np.float32))
    out["action"] = list(actions.astype(np.float32))
    out["timestamp"] = np.arange(len(source_frame_float), dtype=np.float32) / float(fps)
    out["frame_index"] = np.arange(len(source_frame_float), dtype=np.int64)
    out["episode_index"] = int(episode_index)
    out["index"] = np.arange(global_start_index, global_start_index + len(source_frame_float), dtype=np.int64)
    out["task_index"] = int(source_df["task_index"].iloc[0]) if "task_index" in source_df and len(source_df) else 0
    out["alignment.source_episode_index"] = int(episode_index)
    out["alignment.source_frame_float"] = source_frame_float
    out["alignment.source_frame_nearest"] = nearest
    out["alignment.has_real_image_start"] = first_use_mask_from_nearest_indices(nearest)
    out["alignment.target_length"] = int(len(source_frame_float))
    out["alignment.target_robot_episode"] = int(target_robot_episode)
    out["alignment.method"] = method
    copy_optional_columns(source_df, out, len(source_frame_float), nearest)
    return out


def copy_optional_columns(source_df: pd.DataFrame, out: pd.DataFrame, target_len: int, nearest: np.ndarray) -> None:
    generated = set(out.columns)
    for col in source_df.columns:
        if col in generated or col in VECTOR_FEATURES:
            continue
        values = source_df[col].to_numpy()
        if col in {"timestamp", "frame_index", "episode_index", "index", "task_index"}:
            continue
        out[col] = [values[int(i)] for i in nearest[:target_len]]


def hardlink_or_copy(src: Path, dst: Path, *, copy_data: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_data:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def decode_video_to_pngs(video_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise OSError("ffmpeg not found in PATH")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vsync",
        "0",
        str(out_dir / "frame_%06d.png"),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def encode_pngs_to_video(frames_dir: Path, video_path: Path, *, fps: int, codec: str, crf: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise OSError("ffmpeg not found in PATH")
    video_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "image2",
        "-r",
        str(fps),
        "-i",
        str(frames_dir / "frame_%06d.png"),
        "-vcodec",
        codec,
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        str(video_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def write_nearest_video(src_video: Path, dst_video: Path, nearest: np.ndarray, *, fps: int, codec: str, crf: int) -> None:
    with tempfile.TemporaryDirectory(prefix="ph2d_align_video_") as tmp:
        tmp_root = Path(tmp)
        src_frames = tmp_root / "src"
        out_frames = tmp_root / "out"
        decode_video_to_pngs(src_video, src_frames)
        out_frames.mkdir(parents=True)
        available = sorted(src_frames.glob("frame_*.png"))
        if not available:
            raise FileNotFoundError(f"No decoded frames from {src_video}")
        for out_idx, src_idx in enumerate(nearest.astype(np.int64), start=1):
            src_idx = int(np.clip(src_idx, 0, len(available) - 1))
            src_frame = src_frames / f"frame_{src_idx + 1:06d}.png"
            if not src_frame.exists():
                src_frame = available[src_idx]
            os.link(src_frame, out_frames / f"frame_{out_idx:06d}.png")
        encode_pngs_to_video(out_frames, dst_video, fps=fps, codec=codec, crf=crf)


def select_target_robot(
    human_len: int,
    robot_records: list[EpisodeRecord],
    *,
    rng: np.random.Generator,
    max_stretch: float,
    template_mode: str,
    method: str = "mvm10",
) -> EpisodeRecord:
    if not robot_records:
        raise ValueError("Expected at least one robot episode")
    max_len = int(max(human_len, np.floor(human_len * max_stretch)))
    # dtw-python's mvmStepPattern is directional in the way we use it:
    # dtw(human_query, robot_reference) has no feasible path when the query is
    # longer than the reference. For MVM methods, choose a robot template that is
    # at least as long as the human episode. This also matches the experiment
    # goal: stretch human timing toward the slower robot timing, not compress it.
    min_len = human_len if method.startswith("mvm") else 1
    candidates = [record for record in robot_records if min_len <= record.length <= max_len]
    if not candidates and method.startswith("mvm"):
        candidates = [record for record in robot_records if record.length >= human_len]
    if not candidates:
        candidates = robot_records
    if template_mode == "sample":
        return candidates[int(rng.integers(0, len(candidates)))]
    return min(candidates, key=lambda record: (abs(record.length - human_len), record.episode_index))


def feature_stats(array: np.ndarray) -> dict[str, Any]:
    if array.ndim == 1:
        array = array[:, None]
    return {
        "min": np.min(array, axis=0).tolist(),
        "max": np.max(array, axis=0).tolist(),
        "mean": np.mean(array, axis=0).tolist(),
        "std": np.std(array, axis=0).tolist(),
        "count": [int(len(array))],
    }


def episode_stats_from_df(df: pd.DataFrame, info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for key, feature in info["features"].items():
        if key not in df.columns:
            continue
        if feature["dtype"] == "string":
            continue
        if key in VECTOR_FEATURES:
            stats[key] = feature_stats(vector_column(df, key).astype(np.float64))
        elif key.startswith("alignment."):
            if feature["dtype"] == "bool":
                arr = df[key].astype(np.float32).to_numpy()
            elif feature["dtype"] in {"int64", "float32"}:
                arr = df[key].to_numpy(dtype=np.float64)
            else:
                continue
            stats[key] = feature_stats(arr)
        elif feature["dtype"] == "video":
            c = int(feature["shape"][0])
            stats[key] = {
                "min": np.zeros((c, 1, 1), dtype=np.float64).tolist(),
                "max": np.ones((c, 1, 1), dtype=np.float64).tolist(),
                "mean": np.full((c, 1, 1), 0.5, dtype=np.float64).tolist(),
                "std": np.full((c, 1, 1), 0.5, dtype=np.float64).tolist(),
                "count": [int(len(df))],
            }
    return stats


def aggregate_stats(stats_rows: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    keys = sorted({key for row in stats_rows for key in row})
    for key in keys:
        arrays = []
        for row in stats_rows:
            if key in row:
                count = int(np.asarray(row[key]["count"]).reshape(-1)[0])
                mean = np.asarray(row[key]["mean"], dtype=np.float64)
                arrays.append((count, mean, np.asarray(row[key]["std"], dtype=np.float64), np.asarray(row[key]["min"]), np.asarray(row[key]["max"])))
        total = sum(item[0] for item in arrays)
        mean = sum(count * mean for count, mean, *_ in arrays) / max(total, 1)
        second = sum(count * (std**2 + mean_i**2) for count, mean_i, std, *_ in arrays) / max(total, 1)
        std = np.sqrt(np.maximum(second - mean**2, 0.0))
        out[key] = {
            "min": np.minimum.reduce([item[3] for item in arrays]).tolist(),
            "max": np.maximum.reduce([item[4] for item in arrays]).tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "count": [int(total)],
        }
    return out


def prepare_destination(src_root: Path, dst_root: Path, overwrite: bool) -> None:
    if dst_root.exists():
        if not overwrite:
            raise FileExistsError(f"{dst_root} already exists; pass --overwrite")
        if dst_root.resolve() == src_root.resolve():
            raise ValueError("Refusing to overwrite source dataset root")
        shutil.rmtree(dst_root)
    (dst_root / "meta").mkdir(parents=True, exist_ok=True)
    (dst_root / "data").mkdir(parents=True, exist_ok=True)


def write_info(src_root: Path, dst_root: Path, src_info: dict[str, Any], total_episodes: int, total_frames: int) -> dict[str, Any]:
    info = json.loads(json.dumps(src_info))
    info["total_episodes"] = int(total_episodes)
    info["total_frames"] = int(total_frames)
    info["splits"] = {"train": f"0:{total_episodes}"}
    features = info.setdefault("features", {})
    features.update(ALIGNMENT_FEATURES)
    # Keep task count and task table from the source dataset.
    (dst_root / "meta" / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    return info


def copy_static_meta(src_root: Path, dst_root: Path) -> None:
    for filename in ["tasks.jsonl", "gripper_stats.json"]:
        src = src_root / "meta" / filename
        if src.exists():
            shutil.copy2(src, dst_root / "meta" / filename)


def build_episode_records(manifest: pd.DataFrame, source_df_by_ep: dict[int, dict[str, Any]]) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    for row in manifest.itertuples(index=False):
        ep = int(row.episode_index)
        source_info = source_df_by_ep.get(ep, {})
        records.append(
            EpisodeRecord(
                episode_index=ep,
                source_type=str(row.source_type),
                coarse_task=str(row.coarse_task),
                length=int(row.length),
                task_index=int(source_info.get("task_index", -1)),
            )
        )
    return records


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    src_root = args.src_root.resolve()
    dst_root = args.dst_root.resolve()
    src_info = json.loads((src_root / "meta" / "info.json").read_text())
    fps = int(src_info["fps"])
    video_keys = [
        key for key, feature in src_info["features"].items() if isinstance(feature, dict) and feature.get("dtype") == "video"
    ]
    manifest = load_manifest(args.manifest, args.coarse_tasks)
    source_payload = json.loads((src_root / "meta" / "ph2d_episode_sources.json").read_text())
    source_by_ep = {int(row["episode_index"]): row for row in source_payload.get("episodes", [])}
    all_records = build_episode_records(manifest, source_by_ep)
    all_records.sort(key=lambda record: record.episode_index)
    by_task_source: dict[str, dict[str, list[EpisodeRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in all_records:
        by_task_source[record.coarse_task][record.source_type].append(record)

    selected_records = all_records
    if args.limit_episodes is not None:
        selected_records = selected_records[: args.limit_episodes]

    prepare_destination(src_root, dst_root, args.overwrite)
    copy_static_meta(src_root, dst_root)
    rng = np.random.default_rng(args.seed)
    output_info = write_info(src_root, dst_root, src_info, total_episodes=len(selected_records), total_frames=0)
    src_episodes_by_ep = {int(row["episode_index"]): row for row in load_jsonl(src_root / "meta" / "episodes.jsonl")}

    global_index = 0
    episodes_rows: list[dict[str, Any]] = []
    episode_stats_rows: list[dict[str, Any]] = []
    stats_payloads: list[dict[str, dict[str, Any]]] = []
    out_sources: list[dict[str, Any]] = []
    summary: Counter = Counter()
    examples: list[dict[str, Any]] = []

    for record in tqdm(selected_records, desc="align episodes", unit="ep"):
        src_parquet = episode_parquet_path(src_root, src_info, record.episode_index)
        source_df = pd.read_parquet(src_parquet)
        if record.source_type == "robot":
            out_df = build_passthrough_robot_frame_table(
                source_df, episode_index=record.episode_index, global_start_index=global_index, fps=fps
            )
            target_record = record
            source_frames = out_df["alignment.source_frame_nearest"].to_numpy(dtype=np.int64)
        elif record.source_type == "human":
            robot_records = by_task_source[record.coarse_task].get("robot", [])
            target_record = select_target_robot(
                record.length,
                robot_records,
                rng=rng,
                max_stretch=args.max_stretch,
                template_mode=args.template_mode,
                method=args.method,
            )
            robot_df = pd.read_parquet(episode_parquet_path(src_root, src_info, target_record.episode_index))
            source_frames_float = source_frames_from_dtw(
                human_actions=vector_column(source_df, "action"),
                robot_actions=vector_column(robot_df, "action"),
                human_hand_mode=str(source_by_ep.get(record.episode_index, {}).get("hand_mode", "unknown")),
                robot_hand_mode=str(source_by_ep.get(target_record.episode_index, {}).get("hand_mode", "unknown")),
                target_len=target_record.length,
                method=args.method,
            )
            out_df = build_aligned_human_frame_table(
                source_df,
                episode_index=record.episode_index,
                global_start_index=global_index,
                fps=fps,
                source_frame_float=source_frames_float,
                target_robot_episode=target_record.episode_index,
                method=args.method,
            )
            source_frames = out_df["alignment.source_frame_nearest"].to_numpy(dtype=np.int64)
        else:
            raise ValueError(f"Unsupported source_type={record.source_type!r} for episode {record.episode_index}")

        dst_parquet = output_episode_parquet_path(dst_root, output_info, record.episode_index)
        dst_parquet.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(dst_parquet, index=False)

        if not args.skip_videos:
            for video_key in video_keys:
                src_video = episode_video_path(src_root, src_info, record.episode_index, video_key)
                dst_video = output_episode_video_path(dst_root, output_info, record.episode_index, video_key)
                if record.source_type == "robot":
                    hardlink_or_copy(src_video, dst_video, copy_data=args.copy_robot_videos)
                else:
                    write_nearest_video(src_video, dst_video, source_frames, fps=fps, codec=args.video_codec, crf=args.crf)

        src_episode_info = src_episodes_by_ep.get(record.episode_index, {})
        episodes_rows.append(
            {
                "episode_index": int(record.episode_index),
                "tasks": src_episode_info.get("tasks", []),
                "length": int(len(out_df)),
                "original_episode_index": int(record.episode_index),
                "alignment_method": "passthrough" if record.source_type == "robot" else args.method,
                "alignment_target_robot_episode": int(target_record.episode_index),
                "alignment_source_type": record.source_type,
                "alignment_coarse_task": record.coarse_task,
            }
        )
        ep_stats = episode_stats_from_df(out_df, output_info)
        stats_payloads.append(ep_stats)
        episode_stats_rows.append({"episode_index": int(record.episode_index), "stats": ep_stats})
        source_record = dict(source_by_ep.get(record.episode_index, {"episode_index": record.episode_index}))
        source_record.update(
            {
                "alignment_method": "passthrough" if record.source_type == "robot" else args.method,
                "alignment_target_robot_episode": int(target_record.episode_index),
                "aligned_num_frames": int(len(out_df)),
                "state_mode": "previous_action",
            }
        )
        out_sources.append(source_record)
        if len(examples) < 20:
            examples.append(
                {
                    "episode_index": int(record.episode_index),
                    "source_type": record.source_type,
                    "coarse_task": record.coarse_task,
                    "source_length": int(record.length),
                    "aligned_length": int(len(out_df)),
                    "target_robot_episode": int(target_record.episode_index),
                    "target_robot_length": int(target_record.length),
                    "real_image_start_rows": int(out_df["alignment.has_real_image_start"].sum()),
                }
            )
        summary[f"{record.source_type}_episodes"] += 1
        summary[f"{record.source_type}_source_frames"] += int(record.length)
        summary[f"{record.source_type}_aligned_frames"] += int(len(out_df))
        global_index += len(out_df)

    output_info["total_frames"] = int(global_index)
    (dst_root / "meta" / "info.json").write_text(json.dumps(output_info, indent=2, ensure_ascii=False) + "\n")
    write_jsonl(dst_root / "meta" / "episodes.jsonl", episodes_rows)
    write_jsonl(dst_root / "meta" / "episodes_stats.jsonl", episode_stats_rows)
    (dst_root / "meta" / "stats.json").write_text(json.dumps(aggregate_stats(stats_payloads), indent=2) + "\n")
    out_source_payload = {
        **source_payload,
        "robot_state_mode": "previous_action",
        "alignment": {
            "src_root": str(src_root),
            "method": args.method,
            "template_mode": args.template_mode,
            "max_stretch": args.max_stretch,
            "coarse_tasks": args.coarse_tasks,
            "human_action": "dtw_to_same_coarse_task_robot_length",
            "robot_action": "unchanged",
            "state": "rebuilt_from_previous_action_for_human_and_robot",
            "human_video": "nearest_source_frame_reencoded",
            "robot_video": "hardlink_or_copy",
        },
        "episodes": out_sources,
    }
    (dst_root / "meta" / "ph2d_episode_sources.json").write_text(
        json.dumps(out_source_payload, indent=2, ensure_ascii=False) + "\n"
    )
    build_summary = {
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "manifest": str(args.manifest),
        "summary": dict(summary),
        "examples": examples,
        "skip_videos": bool(args.skip_videos),
    }
    (dst_root / "meta" / "h2r_alignment_build_summary.json").write_text(
        json.dumps(build_summary, indent=2, ensure_ascii=False) + "\n"
    )
    return build_summary


def main() -> None:
    args = parse_args()
    summary = build_dataset(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
