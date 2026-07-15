#!/usr/bin/env python3
"""Write PH2D H2R alignment ablation configs.

The E0-E4 configs are designed to isolate why human/robot VLM embeddings remain
separable. They all use the all-shared-task canonical prompt/response dataset and
change one alignment pressure at a time.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_SPLITS = Path("/data/OpenTau/claude/ph2d_v21/ph2d_splits_h2r.json")
DEFAULT_BASE_CONFIG = Path(
    "/data/OpenTau/configs/ph2d/train_ph2d_shared_h2r_50_50_canonical_prompt_response_pi05.json"
)
DEFAULT_RESPONSE_ROOT = Path("/data/ph2d/duzetao/ph2d_20dim_v21_all_global_response")
DEFAULT_OUTPUT_DIR = Path("/data/OpenTau/configs/ph2d")
DEFAULT_REPO_ID = "duzetao/ph2d_20dim_v21_video"


CANONICAL_PROMPT_RESPONSE_MAPPING = {
    "camera0": "observation.images.left",
    "state": "observation.state",
    "actions": "action",
    "prompt": "response",
    "response": "response",
}


EXPERIMENTS: dict[str, dict[str, Any]] = {
    "E0_constant_image_zero_state_response_only": {
        "name": "pi05_ph2d_align_E0_constant_image_zero_state_response_only",
        "notes": (
            "H2R alignment sanity check: constant image, zero state, canonical "
            "prompt/response, response CE only, no discrete action prefix."
        ),
        "loss_weighting": {"MSE": 0, "CE": 1},
        "policy_updates": {
            "predict_response": True,
            "fast_action_ce_weight": 0.0,
            "include_discrete_actions_in_prefix": False,
            "constant_image_inputs": True,
            "zero_state_inputs": True,
        },
        "tags": ["align_E0", "response_only", "constant_image", "zero_state"],
    },
    "E1_real_image_zero_state_response_only": {
        "name": "pi05_ph2d_align_E1_real_image_zero_state_response_only",
        "notes": (
            "H2R alignment ablation: real image, zero state, canonical "
            "prompt/response, response CE only, no discrete action prefix."
        ),
        "loss_weighting": {"MSE": 0, "CE": 1},
        "policy_updates": {
            "predict_response": True,
            "fast_action_ce_weight": 0.0,
            "include_discrete_actions_in_prefix": False,
            "constant_image_inputs": False,
            "zero_state_inputs": True,
        },
        "tags": ["align_E1", "response_only", "real_image", "zero_state"],
    },
    "E2_real_image_real_state_response_only": {
        "name": "pi05_ph2d_align_E2_real_image_real_state_response_only",
        "notes": (
            "H2R alignment ablation: real image, real state, canonical "
            "prompt/response, response CE only, no discrete action prefix."
        ),
        "loss_weighting": {"MSE": 0, "CE": 1},
        "policy_updates": {
            "predict_response": True,
            "fast_action_ce_weight": 0.0,
            "include_discrete_actions_in_prefix": False,
            "constant_image_inputs": False,
            "zero_state_inputs": False,
        },
        "tags": ["align_E2", "response_only", "real_image", "real_state"],
    },
    "E3_real_image_real_state_response_fast_ce": {
        "name": "pi05_ph2d_align_E3_real_image_real_state_response_fast_ce",
        "notes": (
            "H2R alignment ablation: real image/state, canonical prompt/response, "
            "response CE plus FAST action CE, no flow MSE."
        ),
        "loss_weighting": {"MSE": 0, "CE": 1},
        "policy_updates": {
            "predict_response": True,
            "fast_action_ce_weight": 1.0,
            "include_discrete_actions_in_prefix": True,
            "constant_image_inputs": False,
            "zero_state_inputs": False,
        },
        "tags": ["align_E3", "response_ce", "fast_ce", "no_mse"],
    },
    "E4_full_6E": {
        "name": "pi05_ph2d_align_E4_full_6E",
        "notes": (
            "H2R alignment full control matching 6E: real image/state, canonical "
            "prompt/response, response CE, FAST action CE, and flow MSE."
        ),
        "loss_weighting": {"MSE": 1, "CE": 1},
        "policy_updates": {
            "predict_response": True,
            "fast_action_ce_weight": 1.0,
            "include_discrete_actions_in_prefix": True,
            "constant_image_inputs": False,
            "zero_state_inputs": False,
        },
        "tags": ["align_E4", "full_6E"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--base_config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--response_root", type=Path, default=DEFAULT_RESPONSE_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--repo_id", default=DEFAULT_REPO_ID)
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument("--save_freq", type=int, default=5_000)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def dataset_entry(repo_id: str, root: Path, episodes: list[int]) -> dict[str, Any]:
    return {
        "repo_id": repo_id,
        "root": str(root),
        "episodes": episodes,
        "data_features_name_mapping": CANONICAL_PROMPT_RESPONSE_MAPPING,
    }


def make_config(
    base_cfg: dict[str, Any],
    *,
    exp_key: str,
    exp: dict[str, Any],
    repo_id: str,
    response_root: Path,
    human_eps: list[int],
    robot_eps: list[int],
    steps: int,
    save_freq: int,
) -> dict[str, Any]:
    cfg = deepcopy(base_cfg)
    cfg["resume"] = False
    cfg["steps"] = steps
    cfg["save_freq"] = save_freq
    cfg["val_freq"] = 0
    cfg["save_checkpoint"] = True
    cfg["last_checkpoint_only"] = False
    cfg["loss_weighting"] = deepcopy(exp["loss_weighting"])
    cfg["job_name"] = exp["name"]

    cfg.setdefault("policy", {})
    cfg["policy"]["pretrained_path"] = "/data/TensorAuto_pi05_base"
    cfg["policy"]["scheduler_decay_steps"] = steps
    cfg["policy"].update(deepcopy(exp["policy_updates"]))

    cfg.setdefault("scheduler", {})
    cfg["scheduler"]["num_decay_steps"] = steps

    cfg.setdefault("dataset_mixture", {})
    cfg["dataset_mixture"]["weights"] = [0.5, 0.5]
    cfg["dataset_mixture"]["val_split_ratio"] = 0.0
    cfg["dataset_mixture"]["response_drop_prob"] = 0.0
    cfg["dataset_mixture"]["action_freq"] = 30.0
    cfg["dataset_mixture"]["image_resample_strategy"] = "nearest"
    cfg["dataset_mixture"]["vector_resample_strategy"] = "nearest"
    cfg["dataset_mixture"]["datasets"] = [
        dataset_entry(repo_id, response_root, human_eps),
        dataset_entry(repo_id, response_root, robot_eps),
    ]

    cfg.setdefault("wandb", {})
    cfg["wandb"]["name"] = exp["name"]
    cfg["wandb"]["notes"] = exp["notes"]
    base_tags = [tag for tag in cfg["wandb"].get("tags", []) if tag not in exp["tags"]]
    cfg["wandb"]["tags"] = [*base_tags, "alignment_ablation", exp_key, *exp["tags"]]
    return cfg


def main() -> None:
    args = parse_args()
    splits = load_json(args.splits)
    human_eps = [int(ep) for ep in splits["train_shared_human"]]
    robot_eps = [int(ep) for ep in splits["train_shared_robot"]]
    if not human_eps or not robot_eps:
        raise ValueError("Expected non-empty train_shared_human/train_shared_robot split lists")

    base_cfg = load_json(args.base_config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}
    for exp_key, exp in EXPERIMENTS.items():
        cfg = make_config(
            base_cfg,
            exp_key=exp_key,
            exp=exp,
            repo_id=args.repo_id,
            response_root=args.response_root,
            human_eps=human_eps,
            robot_eps=robot_eps,
            steps=args.steps,
            save_freq=args.save_freq,
        )
        path = args.output_dir / f"train_ph2d_align_{exp_key}_pi05.json"
        write_json(path, cfg)
        outputs[exp_key] = str(path)

    summary = {
        "splits": str(args.splits),
        "base_config": str(args.base_config),
        "response_root": str(args.response_root),
        "human_train_episodes": len(human_eps),
        "robot_train_episodes": len(robot_eps),
        "steps": args.steps,
        "save_freq": args.save_freq,
        "outputs": outputs,
    }
    summary_path = args.output_dir / "train_ph2d_align_ablation_config_summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
