#!/usr/bin/env python

# Copyright 2026 Tensor Auto Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datasets
import numpy as np
import pytest

from dataclasses import dataclass
from unittest.mock import MagicMock, patch

from opentau.configs.default import DatasetConfig, DatasetMixtureConfig
from opentau.configs.policies import PreTrainedConfig
from opentau.configs.train import TrainPipelineConfig
from opentau.datasets.factory import make_dataset
from opentau.datasets.utils import get_hf_features_from_features, hf_transform_to_torch
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_REPO_ID


@dataclass
class DummyPolicyConfig(PreTrainedConfig):
    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return None

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        return None

    def get_scheduler_preset(self):
        return None

    def validate_features(self):
        pass


def _masked_start_hf_dataset(features: dict) -> datasets.Dataset:
    action = np.arange(5 * 6, dtype=np.float32).reshape(5, 6)
    state = np.arange(100, 100 + 5 * 6, dtype=np.float32).reshape(5, 6)
    hf_dataset = datasets.Dataset.from_dict(
        {
            "action": action,
            "state": state,
            "alignment.has_real_image_start": np.array([True, False, True, False, True]),
            "timestamp": np.arange(5, dtype=np.float32) / DEFAULT_FPS,
            "frame_index": np.arange(5, dtype=np.int64),
            "episode_index": np.zeros(5, dtype=np.int64),
            "index": np.arange(5, dtype=np.int64),
            "task_index": np.zeros(5, dtype=np.int64),
        },
        features=get_hf_features_from_features(features),
    )
    hf_dataset.set_transform(hf_transform_to_torch)
    return hf_dataset


def test_sample_start_mask_filters_visible_indices_but_keeps_raw_action_chunk(
    tmp_path,
    lerobot_dataset_factory,
    info_factory,
):
    info = info_factory(total_episodes=1, total_frames=5, total_tasks=1, camera_features={})
    info["features"]["alignment.has_real_image_start"] = {
        "dtype": "bool",
        "shape": (1,),
        "names": None,
    }
    hf_dataset = _masked_start_hf_dataset(info["features"])

    dataset = lerobot_dataset_factory(
        root=tmp_path / "masked",
        repo_id=DUMMY_REPO_ID,
        total_episodes=1,
        total_frames=5,
        total_tasks=1,
        info=info,
        hf_dataset=hf_dataset,
        delta_timestamps={"action": [0.0, 1.0 / DEFAULT_FPS, 2.0 / DEFAULT_FPS]},
        sample_start_mask_key="alignment.has_real_image_start",
        standardize=False,
    )

    assert len(dataset) == 3
    assert dataset.sample_start_indices.tolist() == [0, 2, 4]

    item = dataset[1]

    assert item["frame_index"].item() == 2
    assert item["index"].item() == 2
    np.testing.assert_array_equal(item["action"][:, 0].numpy(), np.array([12.0, 18.0, 24.0]))
    np.testing.assert_array_equal(item["action_is_pad"].numpy(), np.array([False, False, False]))


def test_factory_forwards_sample_start_mask_key():
    dataset_cfg = DatasetConfig(
        repo_id=DUMMY_REPO_ID,
        root="/tmp/masked",
        sample_start_mask_key="alignment.has_real_image_start",
    )
    train_cfg = TrainPipelineConfig(
        dataset_mixture=DatasetMixtureConfig(datasets=[dataset_cfg], weights=[1.0]),
        policy=DummyPolicyConfig(),
        batch_size=8,
        val_freq=0,
    )
    meta = MagicMock()
    meta.features = {}
    dataset = MagicMock()

    with (
        patch("opentau.datasets.factory.LeRobotDatasetMetadata", return_value=meta),
        patch("opentau.datasets.factory.LeRobotDataset", return_value=dataset) as dataset_cls,
    ):
        assert make_dataset(dataset_cfg, train_cfg) is dataset

    assert dataset_cls.call_args.kwargs["sample_start_mask_key"] == "alignment.has_real_image_start"
