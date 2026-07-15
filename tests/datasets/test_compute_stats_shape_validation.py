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

import numpy as np

from opentau.datasets.compute_stats import aggregate_stats


def _scalar_stats(value: float) -> dict:
    arr = np.array([value], dtype=np.float32)
    return {
        "min": arr,
        "max": arr,
        "mean": arr,
        "std": np.array([0.0], dtype=np.float32),
        "count": np.array([1], dtype=np.int64),
    }


def test_alignment_mask_with_image_in_name_is_not_validated_as_image_feature():
    stats = aggregate_stats(
        [
            {"alignment.has_real_image_start": _scalar_stats(1.0)},
            {"alignment.has_real_image_start": _scalar_stats(0.0)},
        ]
    )

    assert stats["alignment.has_real_image_start"]["count"].item() == 2
