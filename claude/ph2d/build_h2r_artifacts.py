#!/usr/bin/env python3
"""Build sidecar metadata for controlled PH2D human-to-robot experiments.

This script does not modify the LeRobot dataset. It reads PH2D metadata and
writes experiment sidecars:

  - ph2d_manifest.csv: one row per episode with source, task, coarse group.
  - ph2d_task_groups.json: coarse task definitions and raw task membership.
  - ph2d_splits_h2r.json: episode-level train/test splits.
  - train_h2r_shared_50_50.json: a controlled OpenTau training config.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_DATASET_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_video")
DEFAULT_OUTPUT_DIR = Path("/data/OpenTau/claude/ph2d")
DEFAULT_BASE_CONFIG = Path("/data/OpenTau/configs/ph2d/train_ph2d_pi05.yaml")

SHARED_COARSE_TASKS = [
    "pour_chocolate",
    "pick_soda_can_or_bottle",
    "pick_dynamixel_box",
    "pick_cube",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def clean_task(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.replace("binr", "bin")
    duplicated = (
        "pick a black dynamixel box with the right hand on the purple mat "
        "and place it in the plastic bin"
    )
    text = text.replace(duplicated + duplicated, duplicated)
    return text


def coarse_task(text: str) -> str:
    s = clean_task(text)
    if "pour" in s and "chocolate" in s:
        return "pour_chocolate"
    if "pour water" in s:
        return "pour_water"
    if "green tea" in s:
        return "pour_tea"
    if "dynamixel" in s:
        return "pick_dynamixel_box"
    if "pepsi" in s:
        return "pick_pepsi_bottle"
    if "coke" in s or "coca cola" in s or "mtn" in s:
        return "pick_soda_can_or_bottle"
    if "cube" in s:
        return "pick_cube"
    if "cylindrical container" in s:
        return "pick_cylindrical_container"
    if "zed box" in s:
        return "pick_zed_camera_box"
    if "water bottle" in s:
        return "pick_water_bottle"
    if "clementine" in s:
        return "pick_clementine"
    if "socket" in s:
        return "pick_socket"
    if "straw" in s:
        return "pick_straw"
    if "chocolate bottle" in s:
        return "pick_chocolate_bottle"
    if "box" in s:
        return "pick_box"
    return "other"


def describe_group(name: str) -> dict[str, str]:
    operation = "pour" if name.startswith("pour_") else "pick_place" if name.startswith("pick_") else "unknown"
    object_family = name.removeprefix("pick_").removeprefix("pour_")
    return {"operation": operation, "object_family": object_family}


def build_manifest(dataset_root: Path) -> list[dict[str, Any]]:
    episodes = load_jsonl(dataset_root / "meta" / "episodes.jsonl")
    with (dataset_root / "meta" / "ph2d_episode_sources.json").open() as f:
        source_data = json.load(f)
    source_by_episode = {int(ep["episode_index"]): ep for ep in source_data.get("episodes", [])}

    rows: list[dict[str, Any]] = []
    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        raw_task = ep["tasks"][0] if ep.get("tasks") else ""
        source_meta = source_by_episode.get(ep_idx, {})
        rows.append(
            {
                "episode_index": ep_idx,
                "length": int(ep["length"]),
                "raw_task": raw_task,
                "clean_task": clean_task(raw_task),
                "coarse_task": coarse_task(raw_task),
                "source_type": source_meta.get("source_type", "unknown"),
                "embodiment": source_meta.get("embodiment", "unknown"),
                "source_folder": source_meta.get("source_folder", ""),
            }
        )
    return rows


def build_task_groups(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["coarse_task"]].append(row)

    groups: dict[str, Any] = {}
    for group, group_rows in sorted(by_group.items()):
        sources = Counter(row["source_type"] for row in group_rows)
        embodiments = Counter(row["embodiment"] for row in group_rows)
        clean_tasks = Counter(row["clean_task"] for row in group_rows)
        groups[group] = {
            **describe_group(group),
            "shared_human_robot": {"human", "robot"} <= set(sources),
            "episodes": len(group_rows),
            "frames": sum(int(row["length"]) for row in group_rows),
            "sources": dict(sorted(sources.items())),
            "embodiments": dict(sorted(embodiments.items())),
            "clean_tasks": dict(sorted(clean_tasks.items(), key=lambda kv: (-kv[1], kv[0]))),
        }
    return groups


def split_group(group_rows: list[dict[str, Any]], test_ratio: float, rng: random.Random) -> dict[str, list[int]]:
    split = {"train": [], "test": []}
    by_source: dict[str, list[int]] = defaultdict(list)
    for row in group_rows:
        by_source[row["source_type"]].append(int(row["episode_index"]))

    for episodes in by_source.values():
        episodes = sorted(episodes)
        rng.shuffle(episodes)
        n_test = max(1, round(len(episodes) * test_ratio)) if len(episodes) > 1 else 0
        split["test"].extend(sorted(episodes[:n_test]))
        split["train"].extend(sorted(episodes[n_test:]))
    split["train"].sort()
    split["test"].sort()
    return split


def build_splits(rows: list[dict[str, Any]], test_ratio: float, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["coarse_task"]].append(row)

    split_by_group = {
        group: split_group(by_group[group], test_ratio, rng)
        for group in SHARED_COARSE_TASKS
    }
    train_shared = sorted({ep for split in split_by_group.values() for ep in split["train"]})
    test_shared = sorted({ep for split in split_by_group.values() for ep in split["test"]})
    shared_rows = [row for row in rows if row["coarse_task"] in SHARED_COARSE_TASKS]

    def select(source: str, pool: set[int]) -> list[int]:
        return sorted(
            int(row["episode_index"])
            for row in shared_rows
            if row["source_type"] == source and int(row["episode_index"]) in pool
        )

    return {
        "seed": seed,
        "test_ratio": test_ratio,
        "shared_coarse_tasks": SHARED_COARSE_TASKS,
        "by_coarse_task": split_by_group,
        "train_shared": train_shared,
        "test_shared": test_shared,
        "train_shared_human": select("human", set(train_shared)),
        "train_shared_robot": select("robot", set(train_shared)),
        "test_shared_human": select("human", set(test_shared)),
        "test_shared_robot": select("robot", set(test_shared)),
    }


def write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "episode_index",
        "length",
        "raw_task",
        "clean_task",
        "coarse_task",
        "source_type",
        "embodiment",
        "source_folder",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json_or_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml

        return yaml.safe_load(text)


def write_training_config(base_config: Path, output_path: Path, dataset_root: Path, splits: dict[str, Any]) -> None:
    cfg = deepcopy(load_json_or_yaml(base_config))
    dataset = {
        "repo_id": "duzetao/ph2d_20dim_v21_video",
        "root": str(dataset_root),
    }
    cfg["dataset_mixture"]["datasets"] = [
        {**dataset, "episodes": splits["train_shared_human"]},
        {**dataset, "episodes": splits["train_shared_robot"]},
    ]
    cfg["dataset_mixture"]["weights"] = [0.5, 0.5]
    cfg["dataset_mixture"]["val_split_ratio"] = 0.0
    cfg["val_freq"] = 0
    cfg["job_name"] = "pi05_ph2d_h2r_shared_50_50"
    cfg.setdefault("wandb", {})
    cfg["wandb"]["name"] = "ph2d_h2r_shared_50_50"
    cfg["wandb"]["notes"] = (
        "PH2D controlled H2R run: shared coarse tasks, episode-level split, "
        "human/robot weighted 50/50."
    )
    output_path.write_text(json.dumps(cfg, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--base_config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = build_manifest(args.dataset_root)
    groups = build_task_groups(rows)
    splits = build_splits(rows, args.test_ratio, args.seed)

    manifest_path = args.output_dir / "ph2d_manifest.csv"
    groups_path = args.output_dir / "ph2d_task_groups.json"
    splits_path = args.output_dir / "ph2d_splits_h2r.json"
    config_path = args.output_dir / "train_h2r_shared_50_50.json"

    write_manifest(rows, manifest_path)
    groups_path.write_text(json.dumps(groups, indent=2, ensure_ascii=False) + "\n")
    splits_path.write_text(json.dumps(splits, indent=2) + "\n")
    write_training_config(args.base_config, config_path, args.dataset_root, splits)

    print(f"Wrote {manifest_path}")
    print(f"Wrote {groups_path}")
    print(f"Wrote {splits_path}")
    print(f"Wrote {config_path}")
    print("Shared coarse task summary:")
    for group in SHARED_COARSE_TASKS:
        info = groups[group]
        print(f"  {group}: episodes={info['episodes']} frames={info['frames']} sources={info['sources']}")


if __name__ == "__main__":
    main()
