#!/usr/bin/env python3
"""Write PH2D all-shared-task H2R training configs.

These configs are for the next PH2D diversity experiment:
  - 6D: shared-task human+robot 50/50 action-only.
  - 6E: shared-task human+robot 50/50 with canonical global response CE.
  - 6E-canonical-prompt: same as 6E, but prompt also maps to response.
  - 6F: same as 6E-canonical-prompt, but FAST discrete action CE is disabled.
  - 6G: same as 6E-canonical-prompt, but actions are OpenPI-style chunk-relative deltas.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


DEFAULT_SPLITS = Path("/data/OpenTau/claude/ph2d_v21/ph2d_splits_h2r.json")
DEFAULT_ACTION_BASE = Path("/data/OpenTau/configs/ph2d/train_pick_cube_h2r_50_50_pi05.json")
DEFAULT_RESPONSE_BASE = Path("/data/OpenTau/configs/ph2d/train_pick_cube_h2r_50_50_global_response_pi05.json")
DEFAULT_RAW_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21")
DEFAULT_RESPONSE_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response")
DEFAULT_DELTA_RESPONSE_ROOT = Path(
    "/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response_ee_delta_action_stats"
)
DEFAULT_SUBTASK_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_subtask_response")
DEFAULT_OUTPUT_DIR = Path("/data/OpenTau/configs/ph2d")
DEFAULT_REPO_ID = "duzetao/ph2d_20dim_v21_video"


ACTION_MAPPING = {
    "camera0": "observation.images.left",
    "state": "observation.state",
    "actions": "action",
    "prompt": "task",
}

GLOBAL_RESPONSE_MAPPING = {
    **ACTION_MAPPING,
    "response": "response",
}

CANONICAL_PROMPT_RESPONSE_MAPPING = {
    "camera0": "observation.images.left",
    "state": "observation.state",
    "actions": "action",
    "prompt": "response",
    "response": "response",
}

ORIGINAL_PROMPT_SUBTASK_RESPONSE_MAPPING = {
    "camera0": "observation.images.left",
    "state": "observation.state",
    "actions": "action",
    "prompt": "task",
    "response": "subtask_response",
}

CANONICAL_PROMPT_SUBTASK_RESPONSE_MAPPING = {
    "camera0": "observation.images.left",
    "state": "observation.state",
    "actions": "action",
    "prompt": "response",
    "response": "subtask_response",
}

# PH2D 20D layout: left xyz(3)+rot6d(6), left gripper(1),
# right xyz(3)+rot6d(6), right gripper(1). Grippers stay absolute.
PH2D_EE_DELTA_POSE_SLICES = [[0, 9], [10, 19]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--action_base_config", type=Path, default=DEFAULT_ACTION_BASE)
    parser.add_argument("--response_base_config", type=Path, default=DEFAULT_RESPONSE_BASE)
    parser.add_argument("--raw_root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--response_root", type=Path, default=DEFAULT_RESPONSE_ROOT)
    parser.add_argument("--delta_response_root", type=Path, default=DEFAULT_DELTA_RESPONSE_ROOT)
    parser.add_argument("--subtask_root", type=Path, default=DEFAULT_SUBTASK_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repo_id", default=DEFAULT_REPO_ID)
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument("--save_freq", type=int, default=5_000)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def dataset_entry(repo_id: str, root: Path, episodes: list[int], mapping: dict[str, str]) -> dict:
    return {
        "repo_id": repo_id,
        "root": str(root),
        "episodes": episodes,
        "data_features_name_mapping": mapping,
    }


def common_updates(cfg: dict, *, name: str, notes: str, steps: int, save_freq: int) -> dict:
    cfg = deepcopy(cfg)
    cfg["resume"] = False
    cfg["steps"] = steps
    cfg["save_freq"] = save_freq
    cfg["val_freq"] = 0
    cfg["save_checkpoint"] = True
    cfg["last_checkpoint_only"] = False
    cfg.setdefault("dataset_mixture", {})
    cfg["dataset_mixture"]["weights"] = [0.5, 0.5]
    cfg["dataset_mixture"]["val_split_ratio"] = 0.0
    cfg["dataset_mixture"]["action_freq"] = 30.0
    cfg["dataset_mixture"]["image_resample_strategy"] = "nearest"
    cfg["dataset_mixture"]["vector_resample_strategy"] = "nearest"
    cfg.setdefault("policy", {})
    cfg["policy"]["pretrained_path"] = "/data/TensorAuto_pi05_base"
    cfg["policy"]["scheduler_decay_steps"] = steps
    cfg.setdefault("scheduler", {})
    cfg["scheduler"]["num_decay_steps"] = steps
    cfg.setdefault("wandb", {})
    cfg["wandb"]["name"] = name
    cfg["wandb"]["notes"] = notes
    cfg["wandb"]["tags"] = ["ph2d", "shared_tasks", "h2r"]
    cfg["job_name"] = name
    return cfg


def write_json(path: Path, cfg: dict) -> None:
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    splits = load_json(args.splits)
    human_eps = [int(ep) for ep in splits["train_shared_human"]]
    robot_eps = [int(ep) for ep in splits["train_shared_robot"]]
    if not human_eps or not robot_eps:
        raise ValueError("Expected non-empty train_shared_human/train_shared_robot split lists")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    action_cfg = common_updates(
        load_json(args.action_base_config),
        name="pi05_ph2d_shared_h2r_50_50",
        notes=(
            "PH2D all shared-task H2R action-only run: train_shared_human and "
            "train_shared_robot mixed 50/50."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
    )
    action_cfg["policy"]["predict_response"] = False
    action_cfg["dataset_mixture"].pop("response_drop_prob", None)
    action_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.raw_root, human_eps, ACTION_MAPPING),
        dataset_entry(args.repo_id, args.raw_root, robot_eps, ACTION_MAPPING),
    ]

    response_cfg = common_updates(
        load_json(args.response_base_config),
        name="pi05_ph2d_shared_h2r_50_50_global_response",
        notes=(
            "PH2D all shared-task H2R run with canonical task-level response CE; "
            "input prompt uses the original task text."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
    )
    response_cfg["policy"]["predict_response"] = True
    response_cfg["dataset_mixture"]["response_drop_prob"] = 0.0
    response_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.response_root, human_eps, GLOBAL_RESPONSE_MAPPING),
        dataset_entry(args.repo_id, args.response_root, robot_eps, GLOBAL_RESPONSE_MAPPING),
    ]

    canonical_cfg = common_updates(
        load_json(args.response_base_config),
        name="pi05_ph2d_shared_h2r_50_50_canonical_prompt_response",
        notes=(
            "PH2D all shared-task H2R run with prompt and response both mapped "
            "to the same canonical task-level response text."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
    )
    canonical_cfg["policy"]["predict_response"] = True
    canonical_cfg["dataset_mixture"]["response_drop_prob"] = 0.0
    canonical_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.response_root, human_eps, CANONICAL_PROMPT_RESPONSE_MAPPING),
        dataset_entry(args.repo_id, args.response_root, robot_eps, CANONICAL_PROMPT_RESPONSE_MAPPING),
    ]

    no_fast_ce_cfg = common_updates(
        load_json(args.response_base_config),
        name="pi05_ph2d_shared_h2r_50_50_canonical_prompt_response_no_fast_ce",
        notes=(
            "PH2D all shared-task H2R canonical prompt/response run with FAST "
            "discrete action CE disabled; keeps response CE and flow-matching MSE."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
    )
    no_fast_ce_cfg["policy"]["predict_response"] = True
    no_fast_ce_cfg["policy"]["fast_action_ce_weight"] = 0.0
    no_fast_ce_cfg["wandb"]["tags"] = [*no_fast_ce_cfg["wandb"]["tags"], "no_fast_ce"]
    no_fast_ce_cfg["dataset_mixture"]["response_drop_prob"] = 0.0
    no_fast_ce_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.response_root, human_eps, CANONICAL_PROMPT_RESPONSE_MAPPING),
        dataset_entry(args.repo_id, args.response_root, robot_eps, CANONICAL_PROMPT_RESPONSE_MAPPING),
    ]

    delta_action_cfg = common_updates(
        load_json(args.response_base_config),
        name="pi05_ph2d_shared_h2r_50_50_canonical_prompt_response_delta_action",
        notes=(
            "PH2D all shared-task H2R canonical prompt/response run with end-effector-frame "
            "chunk-relative delta actions; PH2D gripper dimensions stay absolute."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
    )
    delta_action_cfg["policy"]["predict_response"] = True
    delta_action_cfg["policy"]["action_representation"] = "ee_delta"
    delta_action_cfg["policy"]["action_delta_pose_slices"] = PH2D_EE_DELTA_POSE_SLICES
    delta_action_cfg["wandb"]["tags"] = [*delta_action_cfg["wandb"]["tags"], "ee_delta_action"]
    delta_action_cfg["dataset_mixture"]["response_drop_prob"] = 0.0
    delta_action_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.delta_response_root, human_eps, CANONICAL_PROMPT_RESPONSE_MAPPING),
        dataset_entry(args.repo_id, args.delta_response_root, robot_eps, CANONICAL_PROMPT_RESPONSE_MAPPING),
    ]

    original_prompt_subtask_cfg = common_updates(
        load_json(args.response_base_config),
        name="pi05_ph2d_shared_h2r_50_50_original_prompt_subtask_response",
        notes=(
            "PH2D all shared-task H2R run with original task prompt input and "
            "weak per-frame subtask_response CE supervision."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
    )
    original_prompt_subtask_cfg["policy"]["predict_response"] = True
    original_prompt_subtask_cfg["dataset_mixture"]["response_drop_prob"] = 0.0
    original_prompt_subtask_cfg["wandb"]["tags"] = [
        *original_prompt_subtask_cfg["wandb"]["tags"],
        "subtask_response",
        "original_prompt",
    ]
    original_prompt_subtask_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.subtask_root, human_eps, ORIGINAL_PROMPT_SUBTASK_RESPONSE_MAPPING),
        dataset_entry(args.repo_id, args.subtask_root, robot_eps, ORIGINAL_PROMPT_SUBTASK_RESPONSE_MAPPING),
    ]

    canonical_prompt_subtask_cfg = common_updates(
        load_json(args.response_base_config),
        name="pi05_ph2d_shared_h2r_50_50_canonical_prompt_subtask_response",
        notes=(
            "PH2D all shared-task H2R run with canonical task prompt input and "
            "weak per-frame subtask_response CE supervision."
        ),
        steps=args.steps,
        save_freq=args.save_freq,
    )
    canonical_prompt_subtask_cfg["policy"]["predict_response"] = True
    canonical_prompt_subtask_cfg["dataset_mixture"]["response_drop_prob"] = 0.0
    canonical_prompt_subtask_cfg["wandb"]["tags"] = [
        *canonical_prompt_subtask_cfg["wandb"]["tags"],
        "subtask_response",
        "canonical_prompt",
    ]
    canonical_prompt_subtask_cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(args.repo_id, args.subtask_root, human_eps, CANONICAL_PROMPT_SUBTASK_RESPONSE_MAPPING),
        dataset_entry(args.repo_id, args.subtask_root, robot_eps, CANONICAL_PROMPT_SUBTASK_RESPONSE_MAPPING),
    ]

    outputs = {
        "action_only_config": args.output_dir / "train_ph2d_shared_h2r_50_50_pi05.json",
        "global_response_config": args.output_dir / "train_ph2d_shared_h2r_50_50_global_response_pi05.json",
        "canonical_prompt_response_config": args.output_dir
        / "train_ph2d_shared_h2r_50_50_canonical_prompt_response_pi05.json",
        "canonical_prompt_response_no_fast_ce_config": args.output_dir
        / "train_ph2d_shared_h2r_50_50_canonical_prompt_response_no_fast_ce_pi05.json",
        "canonical_prompt_response_delta_action_config": args.output_dir
        / "train_ph2d_shared_h2r_50_50_canonical_prompt_response_delta_action_pi05.json",
        "original_prompt_subtask_response_config": args.output_dir
        / "train_ph2d_shared_h2r_50_50_original_prompt_subtask_response_pi05.json",
        "canonical_prompt_subtask_response_config": args.output_dir
        / "train_ph2d_shared_h2r_50_50_canonical_prompt_subtask_response_pi05.json",
    }
    write_json(outputs["action_only_config"], action_cfg)
    write_json(outputs["global_response_config"], response_cfg)
    write_json(outputs["canonical_prompt_response_config"], canonical_cfg)
    write_json(outputs["canonical_prompt_response_no_fast_ce_config"], no_fast_ce_cfg)
    write_json(outputs["canonical_prompt_response_delta_action_config"], delta_action_cfg)
    write_json(outputs["original_prompt_subtask_response_config"], original_prompt_subtask_cfg)
    write_json(outputs["canonical_prompt_subtask_response_config"], canonical_prompt_subtask_cfg)

    summary = {
        "splits": str(args.splits),
        "raw_root": str(args.raw_root),
        "response_root": str(args.response_root),
        "delta_response_root": str(args.delta_response_root),
        "subtask_root": str(args.subtask_root),
        "human_train_episodes": len(human_eps),
        "robot_train_episodes": len(robot_eps),
        "steps": args.steps,
        "save_freq": args.save_freq,
        **{key: str(path) for key, path in outputs.items()},
    }
    summary_path = args.output_dir / "train_ph2d_shared_h2r_config_summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
