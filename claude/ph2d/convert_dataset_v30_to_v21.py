#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""
Convert LeRobot dataset from v3.0 to v2.1 format.

v3.0 (file-based):
- data/chunk-xxx/file-xxx.parquet (multiple episodes per file)
- videos/CAMERA/chunk-xxx/file-xxx.mp4 (multiple episodes per video)
- meta/episodes/*.parquet, meta/tasks.parquet, meta/stats.json

v2.1 (episode-based):
- data/chunk-000/episode_000000.parquet (one file per episode)
- videos/chunk-000/CAMERA/episode_000000.mp4 (one video per episode)
- meta/episodes.jsonl, meta/tasks.jsonl, meta/episodes_stats.jsonl

Usage:

Convert a local dataset (in-place or to new directory):
```bash
python src/lerobot/datasets/v21/convert_dataset_v30_to_v21.py \
    --root /media/duzt/Expansion/duzt/ph2d_lerobot/duzetao/ph2d_20dim
```

Convert from hub:
```bash
python src/lerobot/datasets/v21/convert_dataset_v30_to_v21.py \
    --repo-id lerobot/pusht
```

"""

import argparse
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import jsonlines
import pandas as pd
import pyarrow as pa
import tqdm
from datasets import Dataset, Features, Image
from huggingface_hub import HfApi, snapshot_download

from lerobot.datasets.compute_stats import compute_episode_stats
from lerobot.datasets.utils import (
    EPISODES_DIR,
    LEGACY_EPISODES_PATH,
    LEGACY_EPISODES_STATS_PATH,
    LEGACY_TASKS_PATH,
    cast_stats_to_numpy,
    get_hf_features_from_features,
    load_info,
    load_nested_dataset,
    serialize_dict,
    write_info,
)
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.utils import init_logging

V21 = "v2.1"
V30 = "v3.0"

# v2.1 paths
LEGACY_DATA_PATH = "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet"
LEGACY_VIDEO_PATH = "videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def validate_local_dataset_version(local_path: Path) -> None:
    """Validate that the local dataset has the expected v3.0 version."""
    info = load_info(local_path)
    dataset_version = info.get("codebase_version", "unknown")
    if dataset_version != V30:
        raise ValueError(
            f"Local dataset has codebase version '{dataset_version}', expected '{V30}'. "
            f"This script is specifically for converting v3.0 datasets to v2.1."
        )


def load_jsonlines(fpath: Path) -> list[Any]:
    with jsonlines.open(fpath, "r") as reader:
        return list(reader)


def extract_video_segment(
    input_path: Path,
    output_path: Path,
    start_timestamp: float,
    end_timestamp: float,
    fps: int,
) -> None:
    """Extract a video segment using ffmpeg."""
    duration = end_timestamp - start_timestamp
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "/usr/local/bin/ffmpeg",
        "-y",
        "-ss",
        str(start_timestamp),
        "-i",
        str(input_path),
        "-t",
        str(duration),
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-an",
        str(output_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def get_image_keys(root: Path) -> list[str]:
    info = load_info(root)
    return [k for k, ft in info["features"].items() if ft["dtype"] == "image"]


def get_video_keys(root: Path) -> list[str]:
    info = load_info(root)
    return [k for k, ft in info["features"].items() if ft["dtype"] == "video"]


def convert_data(
    root: Path, new_root: Path, episodes: Dataset, video_keys: list[str], fps: int
) -> None:
    """Split v3.0 data parquet files into per-episode parquet files (v2.1 format)."""
    logging.info("Converting data files from v3.0 to v2.1...")

    info = load_info(root)
    features = get_hf_features_from_features(info["features"])
    image_keys = get_image_keys(root)

    # Load full dataset
    full_dataset = load_nested_dataset(root / "data", features=features)

    chunk_idx = 0
    for ep_idx in tqdm.tqdm(range(len(episodes)), desc="Splitting data by episode"):
        ep = episodes[ep_idx]
        from_idx = int(ep["dataset_from_index"])
        to_idx = int(ep["dataset_to_index"])

        ep_data = full_dataset.select(range(from_idx, to_idx))

        # Update VideoFrame paths and timestamps for v2.1 per-episode videos
        if video_keys:
            from_ts_map = {k: float(ep[f"videos/{k}/from_timestamp"]) for k in video_keys}

            def _update_row(row, idx, _from_ts=from_ts_map, _keys=video_keys):
                return _update_video_frames(row, _from_ts, _keys, ep_idx, chunk_idx)

            ep_data = ep_data.map(_update_row, with_indices=True)

        out_path = new_root / LEGACY_DATA_PATH.format(chunk_index=chunk_idx, episode_index=ep_idx)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if image_keys:
            schema = pa.Schema.from_pandas(ep_data.to_pandas())
            hf_features = Features.from_arrow_schema(schema)
            for key in image_keys:
                hf_features[key] = Image()
            ep_data = Dataset(ep_data.data, features=hf_features)

        ep_data.to_parquet(out_path)


def _update_video_frames(
    row: dict,
    from_ts_map: dict,
    vid_keys: list[str],
    ep_idx: int,
    chunk_idx: int,
) -> dict:
    """Update VideoFrame path and timestamp for v2.1 format."""
    out = dict(row)
    for key in vid_keys:
        if key in out and isinstance(out[key], dict):
            vf = out[key]
            from_ts = from_ts_map.get(key, 0.0)
            new_path = LEGACY_VIDEO_PATH.format(
                chunk_index=chunk_idx, video_key=key, episode_index=ep_idx
            )
            old_ts = vf.get("timestamp", 0.0)
            if hasattr(old_ts, "item"):
                old_ts = old_ts.item()
            new_ts = max(0.0, float(old_ts) - from_ts)
            out[key] = {"path": new_path, "timestamp": new_ts}
    return out


def convert_videos(root: Path, new_root: Path, episodes: Dataset, fps: int) -> None:
    """Extract per-episode video segments from v3.0 combined videos."""
    video_keys = get_video_keys(root)
    if not video_keys:
        return

    info = load_info(root)
    video_path_template = info.get("video_path")
    if not video_path_template:
        return

    logging.info("Converting videos from v3.0 to v2.1...")

    chunk_idx = 0
    for ep_idx in tqdm.tqdm(range(len(episodes)), desc="Extracting video segments"):
        ep = episodes[ep_idx]
        for video_key in video_keys:
            chunk_idx_v = int(ep[f"videos/{video_key}/chunk_index"])
            file_idx = int(ep[f"videos/{video_key}/file_index"])
            from_ts = float(ep[f"videos/{video_key}/from_timestamp"])
            to_ts = float(ep[f"videos/{video_key}/to_timestamp"])

            src_path = root / video_path_template.format(
                video_key=video_key, chunk_index=chunk_idx_v, file_index=file_idx
            )
            dst_path = new_root / LEGACY_VIDEO_PATH.format(
                chunk_index=chunk_idx, video_key=video_key, episode_index=ep_idx
            )

            if src_path.exists():
                extract_video_segment(src_path, dst_path, from_ts, to_ts, fps)


def convert_episodes_metadata(root: Path, new_root: Path, episodes: Dataset) -> None:
    """Convert episodes metadata to v2.1 episodes.jsonl format."""
    logging.info("Converting episodes metadata to episodes.jsonl...")

    out_path = new_root / LEGACY_EPISODES_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with jsonlines.open(out_path, "w") as writer:
        for ep_idx in range(len(episodes)):
            ep = episodes[ep_idx]
            tasks = ep["tasks"]
            if hasattr(tasks, "tolist"):
                tasks = tasks.tolist()
            elif isinstance(tasks, (list, tuple)) and tasks and hasattr(tasks[0], "item"):
                tasks = [t.item() if hasattr(t, "item") else t for t in tasks]
            length = int(ep["length"])
            writer.write({"episode_index": ep_idx, "tasks": tasks, "length": length})


def convert_tasks(root: Path, new_root: Path) -> None:
    """Convert tasks.parquet to tasks.jsonl."""
    logging.info("Converting tasks to tasks.jsonl...")

    tasks_path = root / "meta/tasks.parquet"
    if not tasks_path.exists():
        return

    df = pd.read_parquet(tasks_path)
    out_path = new_root / LEGACY_TASKS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with jsonlines.open(out_path, "w") as writer:
        for idx, row in df.iterrows():
            task_index = int(row["task_index"]) if "task_index" in row else int(idx)
            task = row.get("task", idx)  # v3.0 stores task string as index
            if hasattr(task, "item"):
                task = task.item()
            writer.write({"task_index": task_index, "task": str(task)})


def convert_episodes_stats(root: Path, new_root: Path, episodes_full: Dataset) -> None:
    """Convert per-episode stats to episodes_stats.jsonl."""
    logging.info("Converting stats to episodes_stats.jsonl...")

    out_path = new_root / LEGACY_EPISODES_STATS_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stats_columns = [k for k in episodes_full.column_names if k.startswith("stats/")]
    if not stats_columns:
        # Compute stats from data if not in episodes
        logging.warning("No stats in episodes metadata, computing from data...")
        info = load_info(root)
        features = get_hf_features_from_features(info["features"])
        full_data = load_nested_dataset(root / "data", features=features)

        with jsonlines.open(out_path, "w") as writer:
            for ep_idx in tqdm.tqdm(range(len(episodes_full)), desc="Computing episode stats"):
                ep = episodes_full[ep_idx]
                from_idx = int(ep["dataset_from_index"])
                to_idx = int(ep["dataset_to_index"])
                ep_data = full_data.select(range(from_idx, to_idx))

                ep_dict = {k: ep_data[k] for k in ep_data.column_names}
                ep_stats = compute_episode_stats(ep_dict, info["features"])
                serialized = serialize_dict(ep_stats)
                writer.write({"episode_index": ep_idx, "stats": serialized})
        return

    with jsonlines.open(out_path, "w") as writer:
        for ep_idx in range(len(episodes_full)):
            ep = episodes_full[ep_idx]
            episode_stats = {}
            for col in stats_columns:
                stat_key = col.replace("stats/", "")
                parts = stat_key.split("/")
                if len(parts) == 2:
                    feature_name, stat_name = parts
                    if feature_name not in episode_stats:
                        episode_stats[feature_name] = {}
                    val = ep[col]
                    if hasattr(val, "tolist"):
                        val = val.tolist()
                    elif hasattr(val, "numpy"):
                        val = val.numpy().tolist()
                    episode_stats[feature_name][stat_name] = val

            stats_nested = {k: v for k, v in episode_stats.items()}
            stats_numpy = cast_stats_to_numpy(stats_nested)
            serialized = serialize_dict(stats_numpy)
            writer.write({"episode_index": ep_idx, "stats": serialized})


def convert_info(root: Path, new_root: Path) -> None:
    """Update info.json for v2.1."""
    logging.info("Updating info.json for v2.1...")

    info = load_info(root)
    info["codebase_version"] = V21

    if "total_chunks" in info:
        del info["total_chunks"]
    if "total_videos" in info:
        del info["total_videos"]
    if "data_files_size_in_mb" in info:
        del info["data_files_size_in_mb"]
    if "video_files_size_in_mb" in info:
        del info["video_files_size_in_mb"]

    info["data_path"] = LEGACY_DATA_PATH
    if info.get("video_path"):
        info["video_path"] = LEGACY_VIDEO_PATH
    info["fps"] = int(info["fps"])

    write_info(info, new_root)


def convert_dataset(
    repo_id: str | None = None,
    root: str | Path | None = None,
    output_dir: str | Path | None = None,
    push_to_hub: bool = False,
    branch: str | None = None,
) -> Path:
    """Convert a v3.0 dataset to v2.1 format.

    Args:
        repo_id: HuggingFace repo ID (e.g. lerobot/pusht). If provided, downloads from hub.
        root: Local path to v3.0 dataset. If repo_id is set, uses HF_LEROBOT_HOME/repo_id.
        output_dir: Where to write v2.1 output. Defaults to root + "_v21".
        push_to_hub: Whether to push converted dataset to hub.
        branch: Branch to push to. Defaults to main.

    Returns:
        Path to the converted v2.1 dataset.
    """
    if root is None and repo_id is None:
        raise ValueError("Either repo_id or root must be provided")

    if root is None:
        root = HF_LEROBOT_HOME / repo_id
        if not root.exists():
            snapshot_download(repo_id, repo_type="dataset", revision=V30, local_dir=root)
    else:
        root = Path(root)

    validate_local_dataset_version(root)

    output_dir = Path(output_dir) if output_dir else root.parent / f"{root.name}_v21"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    # Load episodes (with stats columns for episodes_stats)
    episodes_dir = root / EPISODES_DIR
    episodes_full = load_nested_dataset(episodes_dir)
    episodes = episodes_full.select_columns(
        [k for k in episodes_full.column_names if not k.startswith("stats/")]
    )

    info = load_info(root)
    fps = info["fps"]
    video_keys = get_video_keys(root)

    convert_info(root, output_dir)
    convert_tasks(root, output_dir)
    convert_data(root, output_dir, episodes, video_keys, fps)
    convert_videos(root, output_dir, episodes, fps)
    convert_episodes_metadata(root, output_dir, episodes)
    convert_episodes_stats(root, output_dir, episodes_full)
    for name in ["ph2d_episode_sources.json", "gripper_stats.json"]:
        src = root / "meta" / name
        if src.exists():
            shutil.copy2(src, output_dir / "meta" / name)

    # Copy images directory if exists (for use_videos=False datasets)
    images_src = root / "images"
    if images_src.exists():
        shutil.copytree(images_src, output_dir / "images")

    if push_to_hub and repo_id:
        hub_api = HfApi()
        try:
            hub_api.delete_tag(repo_id, tag=V30, repo_type="dataset")
        except Exception:
            pass
        hub_api.upload_folder(
            folder_path=str(output_dir),
            repo_id=repo_id,
            repo_type="dataset",
            revision=branch,
        )
        hub_api.create_tag(repo_id, tag=V21, revision=branch, repo_type="dataset")
        logging.info(f"Pushed v2.1 dataset to {repo_id}")

    return output_dir


if __name__ == "__main__":
    init_logging()
    parser = argparse.ArgumentParser(
        description="Convert LeRobot dataset from v3.0 to v2.1 format."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="HuggingFace repo ID. If provided, downloads from hub.",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Local path to v3.0 dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for v2.1 dataset. Defaults to <root>_v21.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push converted dataset to HuggingFace hub.",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default=None,
        help="Branch to push to. Defaults to main.",
    )

    args = parser.parse_args()
    out = convert_dataset(
        repo_id=args.repo_id,
        root=args.root,
        output_dir=args.output_dir,
        push_to_hub=args.push_to_hub,
        branch=args.branch,
    )
    print(f"Conversion complete. v2.1 dataset written to: {out}")
