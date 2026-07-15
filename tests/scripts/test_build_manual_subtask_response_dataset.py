from __future__ import annotations

import json

import pytest

from claude.ph2d.build_manual_subtask_response_dataset import (
    attach_episode_lengths,
    build_frame_subtask_response,
    load_manual_annotations,
    update_info_json,
)


def test_build_frame_subtask_response_uses_start_as_segment_beginning():
    labels = build_frame_subtask_response(
        [
            {"start": 0, "subtask": "approach the cube"},
            {"start": 2, "subtask": "pick up the cube"},
            {"start": 5, "subtask": "put the cube in the bin"},
        ],
        episode_length=7,
    )

    assert labels == [
        "approach the cube",
        "approach the cube",
        "pick up the cube",
        "pick up the cube",
        "pick up the cube",
        "put the cube in the bin",
        "put the cube in the bin",
    ]


def test_load_manual_annotations_rejects_duplicate_episode_indices(tmp_path):
    annotations = tmp_path / "subtask.jsonl"
    row = {
        "episode_index": 419,
        "source": "human",
        "segments": [{"start": 0, "subtask": "approach the cube"}],
    }
    annotations.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")

    with pytest.raises(ValueError, match="Duplicate episode_index"):
        load_manual_annotations(annotations)


def test_attach_episode_lengths_adds_lengths_without_mutating_rows():
    rows = [
        {"episode_index": 419, "source": "human", "segments": []},
        {"episode_index": 1445, "source": "robot", "segments": []},
    ]
    episodes_by_index = {
        419: {"episode_index": 419, "length": 96},
        1445: {"episode_index": 1445, "length": 257},
    }

    enriched = attach_episode_lengths(rows, episodes_by_index)

    assert enriched[0]["length"] == 96
    assert enriched[1]["length"] == 257
    assert "length" not in rows[0]


def test_update_info_json_adds_subtask_response_feature_and_manual_splits():
    info = {
        "features": {"task": {"dtype": "string", "shape": [1], "names": None}},
        "total_episodes": 999,
        "total_frames": 999,
    }
    rows = [
        {"episode_index": 419, "source": "human", "length": 96},
        {"episode_index": 1445, "source": "robot", "length": 257},
    ]

    updated = update_info_json(info, rows)

    assert updated["total_episodes"] == 2
    assert updated["total_frames"] == 353
    assert updated["splits"]["train_shared_human"] == "0:1"
    assert updated["splits"]["train_shared_robot"] == "1:2"
    assert updated["features"]["subtask_response"]["dtype"] == "string"
