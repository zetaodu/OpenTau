#!/usr/bin/env python3
"""Build a PH2D derivative dataset from manual per-episode subtask labels.

This script consumes a jsonl file like ``/data/subtask.jsonl`` where each row
contains an ``episode_index``, a ``source`` and a list of subtask ``segments``
with frame-start boundaries. It writes a compact LeRobot v2.1 dataset root that
keeps the selected episodes only, copies their parquets/videos, and adds a
``subtask_response`` column aligned to the manual boundaries.

The resulting root is intended for small H2R diagnostic runs, not for full
benchmark training.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


DEFAULT_SRC_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response")
DEFAULT_DST_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_pick_cube_manual_subtask_response")
DEFAULT_ANNOTATIONS = Path("/data/subtask.jsonl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--dst_root", type=Path, default=DEFAULT_DST_ROOT)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--copy_data",
        action="store_true",
        help="Physically copy media/parquet files instead of hard-linking them when possible.",
    )
    return parser.parse_args()


def hardlink_or_copy(src: Path, dst: Path, *, copy_data: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_data:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_manual_annotations(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        episode_index = int(raw["episode_index"])
        if episode_index in seen:
            raise ValueError(f"Duplicate episode_index in {path}: {episode_index}")
        seen.add(episode_index)

        segments: list[dict[str, Any]] = []
        for segment in raw.get("segments", []):
            start = int(segment["start"])
            subtask = str(segment["subtask"]).strip()
            if not subtask:
                raise ValueError(f"Empty subtask label for episode {episode_index}")
            segments.append({"start": start, "subtask": subtask})
        segments.sort(key=lambda item: item["start"])
        if not segments:
            raise ValueError(f"Episode {episode_index} has no segments")

        rows.append(
            {
                "episode_index": episode_index,
                "source": str(raw.get("source", "unknown")),
                "segments": segments,
            }
        )

    rows.sort(key=lambda row: row["episode_index"])
    return rows


def build_frame_subtask_response(segments: list[dict[str, Any]], episode_length: int) -> list[str]:
    labels = [""] * episode_length
    if episode_length <= 0:
        return labels

    for idx, segment in enumerate(segments):
        start = int(segment["start"])
        if start < 0:
            raise ValueError(f"Subtask start must be non-negative, got {start}")
        if start >= episode_length:
            continue

        if idx + 1 < len(segments):
            end = min(int(segments[idx + 1]["start"]), episode_length)
        else:
            end = episode_length

        if end > start:
            labels[start:end] = [str(segment["subtask"])] * (end - start)

    return labels


def episode_parquet_path(root: Path, data_path_template: str, episode_index: int, chunks_size: int) -> Path:
    episode_chunk = episode_index // chunks_size
    return root / data_path_template.format(
        episode_chunk=episode_chunk,
        chunk_index=episode_chunk,
        episode_index=episode_index,
    )


def episode_video_path(
    root: Path,
    video_path_template: str,
    video_key: str,
    episode_index: int,
    chunks_size: int,
) -> Path:
    episode_chunk = episode_index // chunks_size
    return root / video_path_template.format(
        episode_chunk=episode_chunk,
        chunk_index=episode_chunk,
        video_key=video_key,
        episode_index=episode_index,
    )


def load_jsonl_dict(path: Path, key_field: str) -> dict[int, dict[str, Any]]:
    items: dict[int, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        items[int(item[key_field])] = item
    return items


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def attach_episode_lengths(
    selected_rows: list[dict[str, Any]],
    episodes_by_index: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    enriched_rows: list[dict[str, Any]] = []
    for row in selected_rows:
        episode_index = int(row["episode_index"])
        if episode_index not in episodes_by_index:
            raise KeyError(f"Episode {episode_index} not found in meta/episodes.jsonl")
        enriched_rows.append({**row, "length": int(episodes_by_index[episode_index]["length"])})
    return enriched_rows


def update_info_json(src_info: dict[str, Any], selected_rows: list[dict[str, Any]]) -> dict[str, Any]:
    human_rows = [row for row in selected_rows if row["source"] == "human"]
    robot_rows = [row for row in selected_rows if row["source"] == "robot"]
    total_frames = sum(int(row["length"]) for row in selected_rows)
    info = json.loads(json.dumps(src_info))
    info["total_episodes"] = len(selected_rows)
    info["total_frames"] = total_frames
    info["splits"] = {
        "train": f"0:{len(selected_rows)}",
        "manual_subtask": f"0:{len(selected_rows)}",
        "train_shared": f"0:{len(selected_rows)}",
        "train_shared_human": f"0:{len(human_rows)}",
        "train_shared_robot": f"{len(human_rows)}:{len(selected_rows)}",
    }
    features = info.setdefault("features", {})
    features["subtask_response"] = {"dtype": "string", "shape": [1], "names": None}
    return info


def copy_selected_meta(src_root: Path, dst_root: Path, selected_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    src_meta = src_root / "meta"
    dst_meta = dst_root / "meta"
    dst_meta.mkdir(parents=True, exist_ok=True)

    episodes_by_index = load_jsonl_dict(src_meta / "episodes.jsonl", "episode_index")
    episodes_stats_by_index = load_jsonl_dict(src_meta / "episodes_stats.jsonl", "episode_index")
    sources_payload = json.loads((src_meta / "ph2d_episode_sources.json").read_text())
    selected_rows = attach_episode_lengths(selected_rows, episodes_by_index)

    selected_episode_indices = {int(row["episode_index"]) for row in selected_rows}
    info = json.loads((src_meta / "info.json").read_text())
    (dst_meta / "info.json").write_text(json.dumps(update_info_json(info, selected_rows), indent=2) + "\n")

    write_jsonl(
        dst_meta / "episodes.jsonl",
        [episodes_by_index[idx] for idx in sorted(selected_episode_indices)],
    )
    write_jsonl(
        dst_meta / "episodes_stats.jsonl",
        [episodes_stats_by_index[idx] for idx in sorted(selected_episode_indices)],
    )

    filtered_sources = {
        **sources_payload,
        "episodes": [row for row in sources_payload.get("episodes", []) if int(row["episode_index"]) in selected_episode_indices],
    }
    (dst_meta / "ph2d_episode_sources.json").write_text(json.dumps(filtered_sources, indent=2, ensure_ascii=False) + "\n")

    for filename in ["tasks.jsonl", "gripper_stats.json"]:
        shutil.copy2(src_meta / filename, dst_meta / filename)

    return selected_rows


def copy_selected_media(
    src_root: Path,
    dst_root: Path,
    selected_rows: list[dict[str, Any]],
    *,
    copy_data: bool = False,
) -> None:
    info = json.loads((src_root / "meta" / "info.json").read_text())
    data_path = info["data_path"]
    video_path = info["video_path"]
    chunks_size = int(info.get("chunks_size", 10000))
    video_keys = [
        key
        for key, feature in info["features"].items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    ]

    for row in selected_rows:
        ep_idx = int(row["episode_index"])
        chunk_idx = ep_idx // chunks_size
        src_parquet = episode_parquet_path(src_root, data_path, ep_idx, chunks_size)
        dst_parquet = episode_parquet_path(dst_root, data_path, ep_idx, chunks_size)
        df = pd.read_parquet(src_parquet)
        df["subtask_response"] = build_frame_subtask_response(row["segments"], len(df))
        dst_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dst_parquet, index=False)

        for video_key in video_keys:
            src_video = episode_video_path(src_root, video_path, video_key, ep_idx, chunks_size)
            dst_video = episode_video_path(dst_root, video_path, video_key, ep_idx, chunks_size)
            hardlink_or_copy(src_video, dst_video, copy_data=copy_data)


def write_plan(dst_root: Path, rows: list[dict[str, Any]]) -> None:
    human_rows = [row for row in rows if row["source"] == "human"]
    robot_rows = [row for row in rows if row["source"] == "robot"]
    plan = {
        "selected_episodes": [int(row["episode_index"]) for row in rows],
        "human_episodes": [int(row["episode_index"]) for row in human_rows],
        "robot_episodes": [int(row["episode_index"]) for row in robot_rows],
        "total_episodes": len(rows),
        "total_frames": sum(int(row["length"]) for row in rows),
    }
    (dst_root / "meta" / "manual_subtask_response_plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    src_root = args.src_root.resolve()
    dst_root = args.dst_root.resolve()

    if not src_root.is_dir():
        raise FileNotFoundError(src_root)
    if dst_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{dst_root} already exists; pass --overwrite to replace it")
        shutil.rmtree(dst_root)

    selected_rows = load_manual_annotations(args.annotations)
    dst_root.mkdir(parents=True, exist_ok=True)

    selected_rows = copy_selected_meta(src_root, dst_root, selected_rows)
    copy_selected_media(src_root, dst_root, selected_rows, copy_data=args.copy_data)
    write_plan(dst_root, selected_rows)

    print(json.dumps(
        {
            "src_root": str(src_root),
            "dst_root": str(dst_root),
            "annotations": str(args.annotations),
            "selected_episodes": len(selected_rows),
            "human_episodes": sum(1 for row in selected_rows if row["source"] == "human"),
            "robot_episodes": sum(1 for row in selected_rows if row["source"] == "robot"),
        },
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
