#!/usr/bin/env python3
"""Build a PH2D v2.1 derivative with canonical response text for shared tasks.

The source PH2D v2.1 dataset does not contain a ``response`` column. This
script creates a derivative dataset that keeps the LeRobot directory layout,
hard-links videos, rewrites parquet files with an added ``response`` column,
and updates ``meta/info.json`` to declare the new string feature.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd


DEFAULT_SRC_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21")
DEFAULT_DST_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response")
DEFAULT_MANIFEST = Path("/data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv")

DEFAULT_CANONICAL_RESPONSES = {
    "pick_cube": "pick a cube with the right hand and place it in the plastic bin",
    "pick_dynamixel_box": "pick a dynamixel box with the right hand and place it in the plastic bin",
    "pick_soda_can_or_bottle": "pick a soda can or bottle with the right hand and place it in the plastic bin",
    "pour_chocolate": "pour chocolate from the bottle into the cup",
    # Kept available for opt-in experiments, but excluded by the default
    # min-episode threshold because PH2D only has 4 robot episodes.
    "pick_box": "pick a box with the right hand and place it in the plastic bin",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--dst_root", type=Path, default=DEFAULT_DST_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--coarse_tasks",
        nargs="*",
        default=["pick_cube", "pick_dynamixel_box", "pick_soda_can_or_bottle", "pour_chocolate"],
        help="Coarse tasks to receive canonical non-empty responses.",
    )
    parser.add_argument(
        "--min_episodes_per_source",
        type=int,
        default=20,
        help="Require at least this many human and robot episodes per selected coarse task.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the destination directory before writing it.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only print the selected task/episode summary.",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"episode_index", "coarse_task", "source_type", "length"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} missing columns: {sorted(missing)}")
    return df


def validate_tasks(df: pd.DataFrame, coarse_tasks: list[str], min_episodes_per_source: int) -> list[str]:
    selected: list[str] = []
    for task in coarse_tasks:
        rows = df[df["coarse_task"] == task]
        counts = rows.groupby("source_type")["episode_index"].count().to_dict()
        human = int(counts.get("human", 0))
        robot = int(counts.get("robot", 0))
        if human < min_episodes_per_source or robot < min_episodes_per_source:
            print(
                f"Skip {task}: human={human}, robot={robot}, "
                f"min_episodes_per_source={min_episodes_per_source}"
            )
            continue
        if task not in DEFAULT_CANONICAL_RESPONSES:
            raise ValueError(f"No canonical response configured for coarse task: {task}")
        selected.append(task)
    if not selected:
        raise ValueError("No coarse tasks selected after validation")
    return selected


def build_response_by_episode(df: pd.DataFrame, coarse_tasks: list[str]) -> dict[int, str]:
    response_by_episode: dict[int, str] = {}
    for row in df.itertuples(index=False):
        task = str(row.coarse_task)
        if task in coarse_tasks:
            response_by_episode[int(row.episode_index)] = DEFAULT_CANONICAL_RESPONSES[task]
    return response_by_episode


def summarize_selection(df: pd.DataFrame, coarse_tasks: list[str]) -> dict:
    rows = df[df["coarse_task"].isin(coarse_tasks)]
    by_task: dict[str, dict] = {}
    for task, group in rows.groupby("coarse_task"):
        source_counts = group.groupby("source_type")["episode_index"].count().to_dict()
        frame_counts = group.groupby("source_type")["length"].sum().to_dict()
        by_task[task] = {
            "response": DEFAULT_CANONICAL_RESPONSES[task],
            "episodes": int(len(group)),
            "frames": int(group["length"].sum()),
            "source_episodes": {k: int(v) for k, v in sorted(source_counts.items())},
            "source_frames": {k: int(v) for k, v in sorted(frame_counts.items())},
        }
    return {
        "coarse_tasks": coarse_tasks,
        "selected_episodes": int(len(rows)),
        "selected_frames": int(rows["length"].sum()),
        "by_task": by_task,
    }


def ensure_clean_destination(dst_root: Path, overwrite: bool) -> None:
    if dst_root.exists():
        if not overwrite:
            raise FileExistsError(f"{dst_root} already exists; pass --overwrite to replace it")
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True)


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_non_data_files(src_root: Path, dst_root: Path) -> None:
    for src in src_root.rglob("*"):
        rel = src.relative_to(src_root)
        if src.is_dir():
            (dst_root / rel).mkdir(parents=True, exist_ok=True)
            continue
        if rel.parts[0] == "data":
            continue
        if rel == Path("meta/info.json"):
            continue
        hardlink_or_copy(src, dst_root / rel)


def write_info_json(src_root: Path, dst_root: Path) -> None:
    src_info = src_root / "meta" / "info.json"
    dst_info = dst_root / "meta" / "info.json"
    info = json.loads(src_info.read_text())
    features = info.setdefault("features", {})
    features["response"] = {"dtype": "string", "shape": [1], "names": None}
    dst_info.parent.mkdir(parents=True, exist_ok=True)
    dst_info.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


def rewrite_parquets(src_root: Path, dst_root: Path, response_by_episode: dict[int, str]) -> Counter:
    counts: Counter = Counter()
    parquet_paths = sorted((src_root / "data").glob("chunk-*/*.parquet"))
    for idx, src in enumerate(parquet_paths, start=1):
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_parquet(src)
        if "episode_index" in df.columns and len(df) > 0:
            ep_idx = int(df["episode_index"].iloc[0])
        else:
            ep_idx = int(src.stem.split("_")[-1])
        response = response_by_episode.get(ep_idx, "")
        df["response"] = response
        df.to_parquet(dst, index=False)
        counts["episodes"] += 1
        counts["frames"] += len(df)
        if response:
            counts["response_episodes"] += 1
            counts["response_frames"] += len(df)
        if idx % 200 == 0:
            print(f"Rewrote {idx}/{len(parquet_paths)} parquets")
    return counts


def main() -> None:
    args = parse_args()
    df = load_manifest(args.manifest)
    coarse_tasks = validate_tasks(df, args.coarse_tasks, args.min_episodes_per_source)
    response_by_episode = build_response_by_episode(df, coarse_tasks)
    selection = summarize_selection(df, coarse_tasks)

    print(json.dumps(selection, indent=2, ensure_ascii=False))
    if args.dry_run:
        return

    ensure_clean_destination(args.dst_root, args.overwrite)
    copy_non_data_files(args.src_root, args.dst_root)
    write_info_json(args.src_root, args.dst_root)
    counts = rewrite_parquets(args.src_root, args.dst_root, response_by_episode)

    plan = {
        "src_root": str(args.src_root),
        "dst_root": str(args.dst_root),
        "manifest": str(args.manifest),
        "min_episodes_per_source": args.min_episodes_per_source,
        "selection": selection,
        "write_counts": dict(counts),
    }
    plan_path = args.dst_root / "meta" / "response_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.dst_root}")
    print(f"Wrote {plan_path}")


if __name__ == "__main__":
    main()
