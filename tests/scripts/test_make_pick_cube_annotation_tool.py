from __future__ import annotations

import pandas as pd

from claude.ph2d.make_pick_cube_annotation_tool import (
    SUBTASKS,
    build_episode_records,
    frame_indices_for_episode,
    make_jsonl_payload,
)


def test_frame_indices_for_episode_includes_last_frame():
    assert frame_indices_for_episode(length=23, stride=10) == [0, 10, 20, 22]


def test_frame_indices_for_short_episode():
    assert frame_indices_for_episode(length=5, stride=10) == [0, 4]


def test_build_episode_records_selects_balanced_sources():
    manifest = pd.DataFrame(
        [
            {"episode_index": 1, "source_type": "human", "coarse_task": "pick_cube", "length": 100, "clean_task": "pick cube"},
            {"episode_index": 2, "source_type": "human", "coarse_task": "pick_cube", "length": 110, "clean_task": "pick cube"},
            {"episode_index": 3, "source_type": "robot", "coarse_task": "pick_cube", "length": 200, "clean_task": "pick cube"},
            {"episode_index": 4, "source_type": "robot", "coarse_task": "pick_cube", "length": 210, "clean_task": "pick cube"},
            {"episode_index": 5, "source_type": "human", "coarse_task": "pour_chocolate", "length": 120, "clean_task": "pour"},
        ]
    )

    records = build_episode_records(manifest, per_source=1, frame_stride=50)

    assert [r["episode_index"] for r in records] == [1, 3]
    assert records[0]["source"] == "human"
    assert records[1]["source"] == "robot"
    assert records[0]["frame_indices"] == [0, 50, 99]


def test_make_jsonl_payload_uses_fixed_subtasks():
    starts = {
        "approach the cube": 0,
        "pick up the cube": 24,
        "move the cube to the bin": 40,
        "put the cube in the bin": 70,
    }

    payload = make_jsonl_payload(episode_index=419, source="human", starts=starts)

    assert payload["episode_index"] == 419
    assert payload["source"] == "human"
    assert [segment["subtask"] for segment in payload["segments"]] == SUBTASKS
    assert [segment["start"] for segment in payload["segments"]] == [0, 24, 40, 70]
