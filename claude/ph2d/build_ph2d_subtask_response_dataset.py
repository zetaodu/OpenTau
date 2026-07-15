#!/usr/bin/env python3
"""Build a PH2D derivative dataset with coarse per-frame subtask responses.

This is a weak-label generator for H2R alignment experiments.  It keeps the
original task prompt text, preserves the existing global ``response`` column
when present, and adds ``subtask_response`` based on normalized episode time.
The labels intentionally reuse object/target words from each episode's
original prompt instead of collapsing all pick tasks to "object".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


DEFAULT_SRC_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response")
DEFAULT_DST_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_subtask_response")
DEFAULT_MANIFEST = Path("/data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv")
DEFAULT_COARSE_TASKS = [
    "pick_cube",
    "pick_dynamixel_box",
    "pick_soda_can_or_bottle",
    "pour_chocolate",
]

PICK_FALLBACKS = {
    "pick_cube": ("cube", "plastic bin"),
    "pick_dynamixel_box": ("dynamixel box", "plastic bin"),
    "pick_soda_can_or_bottle": ("soda can or bottle", "plastic bin"),
}

PICK_PHASES = [
    (0.00, "approach the {object}"),
    (0.20, "grasp the {object}"),
    (0.35, "lift the {object}"),
    (0.50, "move the {object} to the {target}"),
    (0.75, "place the {object} in the {target}"),
    (0.90, "release the {object}"),
]

POUR_PHASES = [
    (0.00, "approach the {bottle} and {cup}"),
    (0.20, "grasp the {bottle} and {cup}"),
    (0.35, "lift the {bottle}"),
    (0.50, "move the {bottle} above the {cup}"),
    (0.70, "pour the {liquid} into the {cup}"),
    (0.90, "place the {cup} and {bottle} down"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_root", type=Path, default=DEFAULT_SRC_ROOT)
    parser.add_argument("--dst_root", type=Path, default=DEFAULT_DST_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--coarse_tasks", nargs="*", default=DEFAULT_COARSE_TASKS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def clean_phrase(text: str) -> str:
    text = str(text).lower().strip()
    text = text.replace("  ", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" .,")
    for prefix in ("a ", "an ", "the "):
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return text


def _first_match(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return clean_phrase(match.group(1))
    return None


def extract_pick_object_and_target(task_text: str) -> tuple[str, str]:
    text = str(task_text).lower().strip()
    obj = _first_match(
        text,
        [
            r"\b(?:pick up|pick|grasp)\s+(.*?)(?:\s+with the right hand|\s+from the right hand|\s+and\s+(?:place|put)|\s+on the [^,]+? mat|\s+on the [^,]+? plate|$)",
            r"\b(?:pick up|pick|grasp)\s+(.*?)(?:\s+and\s+(?:place|put)|$)",
        ],
    )
    target = _first_match(
        text,
        [
            r"\b(?:place|put)\s+(?:it\s+)?(?:in|into)\s+(.*?)(?:$|,)",
            r"\b(?:place|put)\s+(?:it\s+)?(?:in|into)\s+(.*?)(?:\s*$)",
        ],
    )
    return obj or "object", target or "plastic bin"


def extract_pour_terms(task_text: str) -> dict[str, str]:
    text = str(task_text).lower().strip()
    first_grasp = _first_match(
        text,
        [
            r"\bgrasp\s+(.*?)(?:\s+with the right hand|\s+on the\s+[^,]+|\s*,)",
        ],
    )
    second_grasp = _first_match(
        text,
        [
            r",\s*grasp\s+(.*?)(?:\s+with the left hand|\s*,)",
        ],
    )
    liquid = _first_match(
        text,
        [
            r"\bpour\s+(?:the\s+)?(.*?)\s+into\s+the\s+cup",
            r"\bpour\s+(.*?)\s+into\s+the\s+cup",
        ],
    )
    start = _first_match(text, [r"\bon the\s+([^,]+?)\s+with the right hand"])
    end = _first_match(text, [r"\bplace the bottle on the\s+([^,]+)$"])

    bottle = first_grasp or "chocolate bottle"
    cup = second_grasp or "cup"
    return {
        "bottle": bottle,
        "cup": cup,
        "liquid": liquid or "chocolate",
        "start": start or "",
        "end": end or "",
    }


def _phase_index(progress: float, phases: list[tuple[float, str]]) -> int:
    idx = 0
    for i, (start, _) in enumerate(phases):
        if progress >= start:
            idx = i
        else:
            break
    return idx


def build_subtask_labels(df: pd.DataFrame, coarse_task: str, task_text: str) -> list[str]:
    n = len(df)
    if n == 0:
        return []

    if coarse_task.startswith("pick_"):
        obj, target = extract_pick_object_and_target(task_text)
        if obj == "object" and coarse_task in PICK_FALLBACKS:
            obj, target = PICK_FALLBACKS[coarse_task]
        phases = PICK_PHASES
        values = {"object": obj, "target": target}
    elif coarse_task == "pour_chocolate":
        phases = POUR_PHASES
        values = extract_pour_terms(task_text)
    else:
        return [""] * n

    labels: list[str] = []
    denom = max(n - 1, 1)
    for i in range(n):
        progress = i / denom
        _, template = phases[_phase_index(progress, phases)]
        labels.append(template.format(**values))
    return labels


def load_manifest(path: Path, coarse_tasks: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"episode_index", "clean_task", "coarse_task", "source_type", "length"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} missing columns: {sorted(missing)}")
    return df[df["coarse_task"].isin(coarse_tasks)].copy()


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
    features["subtask_response"] = {"dtype": "string", "shape": [1], "names": None}
    dst_info.parent.mkdir(parents=True, exist_ok=True)
    dst_info.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


def build_episode_metadata(df: pd.DataFrame) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    for row in df.itertuples(index=False):
        out[int(row.episode_index)] = (str(row.coarse_task), str(row.clean_task))
    return out


def rewrite_parquets(src_root: Path, dst_root: Path, episode_meta: dict[int, tuple[str, str]]) -> Counter:
    counts: Counter = Counter()
    examples: dict[str, list[dict[str, str | int]]] = defaultdict(list)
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

        if ep_idx in episode_meta:
            coarse_task, task_text = episode_meta[ep_idx]
            labels = build_subtask_labels(df, coarse_task=coarse_task, task_text=task_text)
            counts["labeled_episodes"] += 1
            counts["labeled_frames"] += len(df)
            if len(examples[coarse_task]) < 3:
                examples[coarse_task].append(
                    {
                        "episode_index": ep_idx,
                        "task": task_text,
                        "first_subtask_response": labels[0] if labels else "",
                        "last_subtask_response": labels[-1] if labels else "",
                    }
                )
        else:
            labels = [""] * len(df)
            counts["unlabeled_episodes"] += 1
            counts["unlabeled_frames"] += len(df)

        df["subtask_response"] = labels
        df.to_parquet(dst, index=False)
        counts["episodes"] += 1
        counts["frames"] += len(df)
        if idx % 200 == 0:
            print(f"Rewrote {idx}/{len(parquet_paths)} parquets")

    counts["examples"] = dict(examples)
    return counts


def summarize_selection(df: pd.DataFrame) -> dict:
    by_task: dict[str, dict] = {}
    for task, group in df.groupby("coarse_task"):
        source_counts = group.groupby("source_type")["episode_index"].count().to_dict()
        frame_counts = group.groupby("source_type")["length"].sum().to_dict()
        by_task[task] = {
            "episodes": int(len(group)),
            "frames": int(group["length"].sum()),
            "source_episodes": {k: int(v) for k, v in sorted(source_counts.items())},
            "source_frames": {k: int(v) for k, v in sorted(frame_counts.items())},
            "unique_prompts": int(group["clean_task"].nunique()),
            "sample_prompts": sorted(group["clean_task"].dropna().unique().tolist())[:10],
        }
    return {
        "selected_episodes": int(len(df)),
        "selected_frames": int(df["length"].sum()),
        "by_task": by_task,
    }


def main() -> None:
    args = parse_args()
    df = load_manifest(args.manifest, args.coarse_tasks)
    if df.empty:
        raise ValueError(f"No selected episodes for coarse_tasks={args.coarse_tasks}")

    selection = summarize_selection(df)
    print(json.dumps(selection, indent=2, ensure_ascii=False))
    if args.dry_run:
        return

    ensure_clean_destination(args.dst_root, args.overwrite)
    copy_non_data_files(args.src_root, args.dst_root)
    write_info_json(args.src_root, args.dst_root)
    counts = rewrite_parquets(args.src_root, args.dst_root, build_episode_metadata(df))

    plan = {
        "src_root": str(args.src_root),
        "dst_root": str(args.dst_root),
        "manifest": str(args.manifest),
        "coarse_tasks": args.coarse_tasks,
        "selection": selection,
        "write_counts": dict(counts),
        "label_strategy": {
            "pick": PICK_PHASES,
            "pour_chocolate": POUR_PHASES,
        },
    }
    plan_path = args.dst_root / "meta" / "subtask_response_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.dst_root}")
    print(f"Wrote {plan_path}")


if __name__ == "__main__":
    main()
