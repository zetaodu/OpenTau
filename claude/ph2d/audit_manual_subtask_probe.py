#!/usr/bin/env python3
"""Audit the PH2D manual-subtask short fine-tuning config.

This checks the exact training sample path:
  1. Load the train config and construct the LeRobot datasets.
  2. Read samples through ``dataset[idx]`` so prompt/response match training.
  3. Compare PI05's on-the-fly ee_delta action conversion against an
     independent numpy implementation.
  4. Verify response text against ``/data/subtask.jsonl`` frame boundaries.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from opentau.configs.train import TrainPipelineConfig
from opentau.datasets.factory import make_dataset_mixture
from opentau.policies.pi05.modeling_pi05 import _apply_action_representation


DEFAULT_CONFIG = Path("/data/OpenTau/configs/ph2d/train_ph2d_pick_cube_manual_subtask_20ep_ee_delta_pi05.json")
DEFAULT_ANNOTATIONS = Path("/data/subtask.jsonl")
DEFAULT_OUTPUT = Path("/data/OpenTau/outputs/ph2d_manual_label/pick_cube/manual_subtask_probe_audit.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max_episodes_per_source", type=int, default=3)
    parser.add_argument("--delta_atol", type=float, default=2e-3)
    return parser.parse_args()


def load_annotations(path: Path) -> dict[int, dict[str, Any]]:
    annotations: dict[int, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row["episode_index"] = int(row["episode_index"])
        row["segments"] = sorted(
            [{"start": int(seg["start"]), "subtask": str(seg["subtask"])} for seg in row["segments"]],
            key=lambda seg: seg["start"],
        )
        annotations[row["episode_index"]] = row
    return annotations


def expected_subtask_for_frame(segments: list[dict[str, Any]], frame_index: int) -> str:
    expected = ""
    for segment in segments:
        if frame_index >= int(segment["start"]):
            expected = str(segment["subtask"])
        else:
            break
    return expected


def representative_frames(segments: list[dict[str, Any]], episode_len: int) -> list[int]:
    frames: set[int] = {0, max(0, episode_len - 1)}
    for idx, segment in enumerate(segments):
        start = int(segment["start"])
        if 0 <= start < episode_len:
            frames.add(start)
        if idx + 1 < len(segments):
            before_next = int(segments[idx + 1]["start"]) - 1
            if 0 <= before_next < episode_len:
                frames.add(before_next)
    return sorted(frames)


def rotation_6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    a1, a2 = rot6d[..., :3], rot6d[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def matrix_to_rotation_6d_np(matrix: np.ndarray) -> np.ndarray:
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def manual_ee_delta(
    actions: torch.Tensor,
    state: torch.Tensor,
    pose_slices: list[list[int]],
) -> torch.Tensor:
    actions_np = actions.detach().cpu().float().numpy()
    state_np = state.detach().cpu().float().numpy()
    converted = actions_np.copy()
    for start, end in pose_slices:
        state_xyz = state_np[..., start : start + 3]
        state_rot = rotation_6d_to_matrix_np(state_np[..., start + 3 : end])
        action_xyz = actions_np[..., start : start + 3]
        action_rot = rotation_6d_to_matrix_np(actions_np[..., start + 3 : end])

        converted[..., start : start + 3] = action_xyz - state_xyz[..., None, :]
        delta_rot = np.swapaxes(state_rot, -1, -2)[..., None, :, :] @ action_rot
        converted[..., start + 3 : end] = matrix_to_rotation_6d_np(delta_rot)
    return torch.from_numpy(converted).to(actions.device)


def episode_start_index(dataset, episode_index: int) -> int:
    return int(dataset.episode_data_index["from"][dataset.epi2idx[int(episode_index)]].item())


def parquet_path(dataset, episode_index: int) -> Path:
    chunks_size = int(dataset.meta.info.get("chunks_size", 10000))
    chunk_index = int(episode_index) // chunks_size
    return dataset.root / dataset.meta.info["data_path"].format(
        episode_chunk=chunk_index,
        chunk_index=chunk_index,
        episode_index=int(episode_index),
    )


def audit_sample(cfg: TrainPipelineConfig, dataset, episode_index: int, frame_index: int, expected_response: str) -> dict:
    local_idx = episode_start_index(dataset, episode_index) + frame_index
    sample = dataset[local_idx]
    raw_df = pd.read_parquet(parquet_path(dataset, episode_index), columns=["task_index"])
    expected_prompt = dataset.meta.tasks[int(raw_df.loc[frame_index, "task_index"])]

    actions = sample["actions"].float().unsqueeze(0)
    state = sample["state"].float().unsqueeze(0)
    model_delta = _apply_action_representation(cfg.policy, {"actions": actions, "state": state})["actions"]
    manual_delta = manual_ee_delta(actions, state, cfg.policy.action_delta_pose_slices)
    delta_err = (model_delta - manual_delta).abs()

    action_is_pad = sample["action_is_pad"]
    valid_steps = int((~action_is_pad).sum().item()) if isinstance(action_is_pad, torch.Tensor) else -1
    valid_delta = model_delta[0, :valid_steps, :20] if valid_steps > 0 else model_delta[0, :, :20]

    return {
        "episode_index": episode_index,
        "frame_index": frame_index,
        "prompt": sample["prompt"],
        "expected_prompt": expected_prompt,
        "prompt_ok": sample["prompt"] == expected_prompt,
        "response": sample["response"],
        "expected_response": expected_response,
        "response_ok": sample["response"] == expected_response,
        "valid_action_steps": valid_steps,
        "state_abs_mean": float(state.abs().mean().item()),
        "ee_delta_abs_mean_valid_pose_dims": float(valid_delta.abs().mean().item()),
        "ee_delta_max_abs_err": float(delta_err.max().item()),
    }


def main() -> None:
    args = parse_args()
    cfg = TrainPipelineConfig.from_pretrained(args.config)
    annotations = load_annotations(args.annotations)
    mixture = make_dataset_mixture(cfg)

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for dataset_idx, dataset in enumerate(mixture.datasets):
        source = "human" if dataset_idx == 0 else "robot"
        # Keep the audit deterministic. Training config should already set
        # history_state_drop_prob=0, but this also prevents unrelated optional
        # metadata/subgoal dropout from changing sample contents while auditing.
        dataset.enable_optional_key_dropout = False
        for episode_index in dataset.episodes[: args.max_episodes_per_source]:
            annotation = annotations[int(episode_index)]
            episode_len = int(dataset.meta.episodes[int(episode_index)]["length"])
            for frame_index in representative_frames(annotation["segments"], episode_len):
                expected_response = expected_subtask_for_frame(annotation["segments"], frame_index)
                row = audit_sample(cfg, dataset, int(episode_index), frame_index, expected_response)
                row["source"] = source
                rows.append(row)
                if not row["prompt_ok"]:
                    failures.append(f"prompt mismatch: ep={episode_index} frame={frame_index}")
                if not row["response_ok"]:
                    failures.append(f"response mismatch: ep={episode_index} frame={frame_index}")
                if row["ee_delta_max_abs_err"] > args.delta_atol:
                    failures.append(
                        f"ee_delta mismatch: ep={episode_index} frame={frame_index} "
                        f"err={row['ee_delta_max_abs_err']:.6g}"
                    )
                if row["state_abs_mean"] == 0.0:
                    failures.append(f"state unexpectedly zero: ep={episode_index} frame={frame_index}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "config": str(args.config),
        "output": str(args.output),
        "checked_rows": len(rows),
        "history_state_drop_prob": cfg.dataset_mixture.history_state_drop_prob,
        "response_drop_prob": cfg.dataset_mixture.response_drop_prob,
        "action_representation": cfg.policy.action_representation,
        "action_delta_pose_slices": cfg.policy.action_delta_pose_slices,
        "max_ee_delta_abs_err": max(row["ee_delta_max_abs_err"] for row in rows),
        "all_prompt_ok": all(row["prompt_ok"] for row in rows),
        "all_response_ok": all(row["response_ok"] for row in rows),
        "failures": failures,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
