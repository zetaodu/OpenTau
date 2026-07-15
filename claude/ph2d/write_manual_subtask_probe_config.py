#!/usr/bin/env python3
"""Write the PH2D manual-subtask 20-episode probe training config."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


DEFAULT_BASE_CONFIG = Path("/data/OpenTau/configs/ph2d/train_ph2d_shared_h2r_50_50_original_prompt_subtask_response_pi05.json")
DEFAULT_DATA_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_pick_cube_manual_subtask_response_ee_delta_action_stats")
DEFAULT_PLAN = Path(
    "/data/ph2d/duzetao/ph2d_20dim_v21_pick_cube_manual_subtask_response/meta/manual_subtask_response_plan.json"
)
DEFAULT_OUTPUT = Path("/data/OpenTau/configs/ph2d/train_ph2d_pick_cube_manual_subtask_20ep_ee_delta_pi05.json")


FEATURE_MAPPING = {
    "camera0": "observation.images.left",
    "state": "observation.state",
    "actions": "action",
    "prompt": "task",
    "response": "subtask_response",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--save_freq", type=int, default=1_000)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    return parser.parse_args()


def dataset_entry(repo_id: str, root: Path, episodes: list[int]) -> dict:
    return {
        "repo_id": repo_id,
        "root": str(root),
        "episodes": episodes,
        "data_features_name_mapping": FEATURE_MAPPING,
    }


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.base_config.read_text())
    plan = json.loads(args.plan.read_text())
    cfg = deepcopy(cfg)

    human_episodes = [int(ep) for ep in plan["human_episodes"]]
    robot_episodes = [int(ep) for ep in plan["robot_episodes"]]
    if not human_episodes or not robot_episodes:
        raise ValueError("Manual subtask plan must contain non-empty human_episodes and robot_episodes")

    repo_id = cfg["dataset_mixture"]["datasets"][0]["repo_id"]
    cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(repo_id, args.data_root, human_episodes),
        dataset_entry(repo_id, args.data_root, robot_episodes),
    ]
    cfg["dataset_mixture"]["weights"] = [0.5, 0.5]
    cfg["dataset_mixture"]["history_state_drop_prob"] = 0.0
    cfg["dataset_mixture"]["response_drop_prob"] = 0.0

    cfg["steps"] = args.steps
    cfg["save_freq"] = args.save_freq
    cfg["val_freq"] = 0
    cfg["num_workers"] = args.num_workers
    cfg["prefetch_factor"] = args.prefetch_factor
    cfg["last_checkpoint_only"] = False

    cfg["scheduler"]["num_decay_steps"] = args.steps
    cfg["policy"]["scheduler_decay_steps"] = args.steps
    cfg["policy"]["predict_response"] = True
    cfg["policy"]["pretrained_path"] = "/data/TensorAuto_pi05_base"
    cfg["policy"]["action_representation"] = "ee_delta"
    cfg["policy"]["action_delta_pose_slices"] = [[0, 9], [10, 19]]

    name = "pi05_ph2d_pick_cube_manual_subtask_20ep_ee_delta"
    cfg["job_name"] = name
    cfg["wandb"]["name"] = name
    cfg["wandb"]["notes"] = (
        "PH2D pick-cube 20-episode manual-subtask probe: original task prompt input, "
        "manual per-frame subtask_response CE, and ee_delta action targets."
    )
    cfg["wandb"]["tags"] = [
        "ph2d",
        "pick_cube",
        "manual_subtask",
        "h2r",
        "20ep",
        "ee_delta",
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cfg, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "data_root": str(args.data_root),
                "human_episodes": len(human_episodes),
                "robot_episodes": len(robot_episodes),
                "steps": args.steps,
                "save_freq": args.save_freq,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
