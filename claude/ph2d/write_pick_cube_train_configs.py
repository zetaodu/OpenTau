#!/usr/bin/env python3
"""Write pick_cube training configs for controlled PH2D H2R runs."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml


DEFAULT_BASE_CONFIG = Path("/data/OpenTau/configs/ph2d/train_ph2d_pi05.yaml")
DEFAULT_MANIFEST = Path("/data/OpenTau/claude/ph2d_v21/ph2d_manifest.csv")
DEFAULT_SPLITS = Path("/data/OpenTau/claude/ph2d_v21/ph2d_splits_h2r.json")
DEFAULT_DATASET_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21")
DEFAULT_OUTPUT_DIR = Path("/data/OpenTau/configs/ph2d")
DEFAULT_REPO_ID = "duzetao/ph2d_20dim_v21_video"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repo_id", default=DEFAULT_REPO_ID)
    parser.add_argument("--coarse_task", default="pick_cube")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--save_freq", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=1000)
    return parser.parse_args()


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def load_split_episodes(splits_path: Path, coarse_task: str) -> list[int]:
    splits = json.loads(splits_path.read_text())
    return [int(ep) for ep in splits["by_coarse_task"][coarse_task]["train"]]


def split_by_source(manifest_path: Path, coarse_task: str, train_episodes: list[int]) -> tuple[list[int], list[int]]:
    manifest = pd.read_csv(manifest_path)
    train_set = set(train_episodes)
    task_rows = manifest[
        (manifest["coarse_task"] == coarse_task)
        & (manifest["episode_index"].isin(train_set))
    ]
    human = sorted(int(ep) for ep in task_rows[task_rows["source_type"] == "human"]["episode_index"])
    robot = sorted(int(ep) for ep in task_rows[task_rows["source_type"] == "robot"]["episode_index"])
    if not human:
        raise ValueError(f"No human train episodes found for {coarse_task}")
    if not robot:
        raise ValueError(f"No robot train episodes found for {coarse_task}")
    return human, robot


def dataset_entry(repo_id: str, root: Path, episodes: list[int]) -> dict:
    return {
        "repo_id": repo_id,
        "root": str(root),
        "episodes": episodes,
    }


def common_updates(cfg: dict, *, name: str, notes: str, steps: int, save_freq: int, seed: int) -> dict:
    cfg = deepcopy(cfg)
    cfg["seed"] = seed
    cfg["resume"] = False
    cfg["steps"] = steps
    cfg["save_freq"] = save_freq
    cfg["val_freq"] = 0
    cfg["save_checkpoint"] = True
    cfg["last_checkpoint_only"] = False
    cfg.setdefault("dataset_mixture", {})
    cfg["dataset_mixture"]["val_split_ratio"] = 0.0
    cfg.setdefault("policy", {})
    cfg["policy"]["pretrained_path"] = "/data/TensorAuto_pi05_base"
    if "scheduler_decay_steps" in cfg["policy"]:
        cfg["policy"]["scheduler_decay_steps"] = steps
    cfg.setdefault("scheduler", {})
    if "num_decay_steps" in cfg["scheduler"]:
        cfg["scheduler"]["num_decay_steps"] = steps
    cfg.setdefault("wandb", {})
    cfg["wandb"]["name"] = name
    cfg["wandb"]["notes"] = notes
    cfg["wandb"]["tags"] = ["ph2d", "pick_cube", "h2r"]
    cfg["job_name"] = name
    return cfg


def write_json(path: Path, cfg: dict) -> None:
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    base_cfg = load_config(args.base_config)
    train_episodes = load_split_episodes(args.splits, args.coarse_task)
    human_eps, robot_eps = split_by_source(args.manifest, args.coarse_task, train_episodes)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    robot_cfg = common_updates(
        base_cfg,
        name="pi05_ph2d_pick_cube_robot_only",
        notes=(
            "PH2D pick_cube control run: robot-only train episodes, "
            "episode-level split from claude/ph2d_v21."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
        seed=args.seed,
    )
    robot_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.dataset_root, robot_eps),
    ]
    robot_cfg["dataset_mixture"]["weights"] = [1.0]

    h2r_cfg = common_updates(
        base_cfg,
        name="pi05_ph2d_pick_cube_h2r_50_50",
        notes=(
            "PH2D pick_cube H2R run: human and robot train episodes mixed 50/50, "
            "episode-level split from claude/ph2d_v21."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
        seed=args.seed,
    )
    h2r_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.dataset_root, human_eps),
        dataset_entry(args.repo_id, args.dataset_root, robot_eps),
    ]
    h2r_cfg["dataset_mixture"]["weights"] = [0.5, 0.5]

    robot_path = args.output_dir / "train_pick_cube_robot_only_pi05.json"
    h2r_path = args.output_dir / "train_pick_cube_h2r_50_50_pi05.json"
    write_json(robot_path, robot_cfg)
    write_json(h2r_path, h2r_cfg)

    summary = {
        "coarse_task": args.coarse_task,
        "dataset_root": str(args.dataset_root),
        "repo_id": args.repo_id,
        "human_train_episodes": len(human_eps),
        "robot_train_episodes": len(robot_eps),
        "steps": args.steps,
        "save_freq": args.save_freq,
        "robot_only_config": str(robot_path),
        "h2r_50_50_config": str(h2r_path),
    }
    summary_path = args.output_dir / "train_pick_cube_config_summary.json"
    write_json(summary_path, summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
