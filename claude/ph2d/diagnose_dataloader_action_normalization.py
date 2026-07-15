#!/usr/bin/env python3
"""Inspect action normalization through the actual OpenTau dataset path.

This is a CPU-only diagnostic.  It constructs ``make_dataset_mixture`` from a
training config, samples items from the wrapped LeRobot datasets, applies the
same action representation conversion and action normalization used by PI05, and
prints tensor statistics.  It does not instantiate PI05 or load FAST.

Example:

python claude/ph2d/diagnose_dataloader_action_normalization.py \
  --config configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_strict_pi05.json \
  --samples-per-dataset 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from opentau.configs.train import TrainPipelineConfig
from opentau.configs.types import FeatureType
from opentau.datasets.factory import make_dataset_mixture
from opentau.datasets.utils import dataset_to_policy_features
from opentau.policies.normalize import Normalize
from opentau.policies.pi05.modeling_pi05 import _apply_action_representation


def _choose_indices(length: int, n: int, rng: np.random.Generator) -> list[int]:
    if length <= 0:
        return []
    if n <= 0 or n >= length:
        return list(range(length))
    return sorted(map(int, rng.choice(length, size=n, replace=False)))


def _stats_line(name: str, tensor: torch.Tensor, mask: torch.Tensor | None = None) -> str:
    data = tensor.detach().to(dtype=torch.float32)
    if mask is not None:
        while mask.ndim < data.ndim:
            mask = mask.unsqueeze(-1)
        data = data[mask.expand_as(data)]
    finite = torch.isfinite(data)
    if not bool(finite.any()):
        return f"{name}: shape={tuple(tensor.shape)} finite=0.000000"
    values = data[finite]
    return (
        f"{name}: shape={tuple(tensor.shape)} finite={finite.float().mean().item():.6f} "
        f"mean={values.mean().item():.6f} std={values.std(unbiased=False).item():.6f} "
        f"min={values.min().item():.6f} max={values.max().item():.6f} "
        f"mean_sq={(values ** 2).mean().item():.6f}"
    )


def _configure_policy_features(cfg: TrainPipelineConfig, meta_features: dict) -> None:
    features = dataset_to_policy_features(meta_features)
    cfg.policy.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    cfg.policy.input_features = {key: ft for key, ft in features.items() if key not in cfg.policy.output_features}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples-per-dataset", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainPipelineConfig.from_pretrained(args.config)
    cfg.num_workers = 0
    cfg.dataloader_batch_size = max(1, args.samples_per_dataset)

    mixture = make_dataset_mixture(cfg)
    _configure_policy_features(cfg, mixture.meta.features)

    input_normalizer = Normalize(cfg.policy.input_features, cfg.policy.normalization_mapping, mixture.meta.stats)
    target_normalizer = Normalize(cfg.policy.output_features, cfg.policy.normalization_mapping, mixture.meta.stats)
    rng = np.random.default_rng(args.seed)

    print(f"config: {args.config}")
    print(f"action_representation={cfg.policy.action_representation}")
    print(f"action_delta_pose_slices={cfg.policy.action_delta_pose_slices}")
    print(f"max_action_dim={cfg.max_action_dim} action feature={cfg.policy.output_features}")
    print(f"dataset lengths={[len(ds) for ds in mixture.datasets]}")
    print(f"dataset weights={mixture.dataset_weights}")

    all_batches = []
    for dataset_idx, dataset in enumerate(mixture.datasets):
        indices = _choose_indices(len(dataset), args.samples_per_dataset, rng)
        if not indices:
            continue
        samples = [dataset[index] for index in indices]
        batch = default_collate(samples)
        all_batches.append(batch)

        converted = _apply_action_representation(cfg.policy, batch)
        input_normalized = input_normalizer(converted)
        normalized = target_normalizer(input_normalized)
        real_mask = ~batch["action_is_pad"].bool() if "action_is_pad" in batch else None

        print(f"\n[dataset {dataset_idx}] sampled_indices={indices[:8]} total={len(indices)}")
        if "state" in batch:
            print(_stats_line("raw state", batch["state"]))
            print(_stats_line("normalized state", input_normalized["state"]))
        print(_stats_line("raw absolute actions", batch["actions"]))
        print(_stats_line("converted actions", converted["actions"]))
        print(_stats_line("normalized actions all time/dims", normalized["actions"]))
        if real_mask is not None:
            print(f"action_is_pad true_ratio={batch['action_is_pad'].float().mean().item():.6f}")
            print(_stats_line("normalized actions real timesteps", normalized["actions"], real_mask))

    if all_batches:
        combined = default_collate([sample for batch in all_batches for sample in _unbatch(batch)])
        converted = _apply_action_representation(cfg.policy, combined)
        input_normalized = input_normalizer(converted)
        normalized = target_normalizer(input_normalized)
        real_mask = ~combined["action_is_pad"].bool() if "action_is_pad" in combined else None
        print("\n[combined]")
        if "state" in combined:
            print(_stats_line("normalized state", input_normalized["state"]))
        print(_stats_line("normalized actions all time/dims", normalized["actions"]))
        if real_mask is not None:
            print(f"action_is_pad true_ratio={combined['action_is_pad'].float().mean().item():.6f}")
            print(_stats_line("normalized actions real timesteps", normalized["actions"], real_mask))


def _unbatch(batch: dict) -> list[dict]:
    batch_size = next(iter(batch.values())).shape[0]
    samples = []
    for index in range(batch_size):
        sample = {}
        for key, value in batch.items():
            sample[key] = value[index]
        samples.append(sample)
    return samples


if __name__ == "__main__":
    main()
