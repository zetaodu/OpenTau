from __future__ import annotations

import numpy as np
import pandas as pd

from claude.ph2d.build_human_to_robot_aligned_v21 import (
    EpisodeRecord,
    build_aligned_human_frame_table,
    build_passthrough_robot_frame_table,
    first_use_mask_from_nearest_indices,
    linear_resample_array,
    matrix_to_rotation_6d,
    previous_action_states,
    resample_actions_with_pose_slerp,
    rotation_6d_to_matrix,
    select_target_robot,
)


def test_first_use_mask_marks_only_first_nearest_frame_use():
    nearest = np.array([0, 0, 1, 1, 2, 2, 2], dtype=np.int64)

    mask = first_use_mask_from_nearest_indices(nearest)

    assert mask.tolist() == [True, False, True, False, True, False, False]


def test_previous_action_states_rebuilds_state_from_action_sequence():
    actions = np.array(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
        ],
        dtype=np.float32,
    )

    states = previous_action_states(actions)

    np.testing.assert_allclose(
        states,
        np.array(
            [
                [1.0, 10.0],
                [1.0, 10.0],
                [2.0, 20.0],
            ],
            dtype=np.float32,
        ),
    )


def test_linear_resample_array_interpolates_each_dimension():
    values = np.array([[0.0, 0.0], [10.0, 20.0]], dtype=np.float32)

    out = linear_resample_array(values, target_len=3)

    np.testing.assert_allclose(out, np.array([[0.0, 0.0], [5.0, 10.0], [10.0, 20.0]]))


def test_build_passthrough_robot_frame_table_keeps_actions_and_rebuilds_state():
    source = pd.DataFrame(
        {
            "observation.state": [
                np.array([100.0, 1000.0], dtype=np.float32),
                np.array([200.0, 2000.0], dtype=np.float32),
            ],
            "action": [
                np.array([1.0, 10.0], dtype=np.float32),
                np.array([2.0, 20.0], dtype=np.float32),
            ],
            "task_index": [7, 7],
        }
    )

    out = build_passthrough_robot_frame_table(source, episode_index=3, global_start_index=20, fps=10)

    assert len(out) == 2
    assert out["episode_index"].tolist() == [3, 3]
    assert out["frame_index"].tolist() == [0, 1]
    assert out["index"].tolist() == [20, 21]
    np.testing.assert_allclose(out["timestamp"].to_numpy(), np.array([0.0, 0.1], dtype=np.float32))
    np.testing.assert_allclose(np.stack(out["action"]), np.array([[1.0, 10.0], [2.0, 20.0]]))
    np.testing.assert_allclose(np.stack(out["observation.state"]), np.array([[1.0, 10.0], [1.0, 10.0]]))
    assert out["alignment.method"].tolist() == ["passthrough", "passthrough"]
    assert out["alignment.has_real_image_start"].tolist() == [True, True]


def test_build_aligned_human_frame_table_resamples_actions_and_nearest_image_source():
    source = pd.DataFrame(
        {
            "observation.state": [
                np.array([0.0, 0.0], dtype=np.float32),
                np.array([1.0, 10.0], dtype=np.float32),
                np.array([2.0, 20.0], dtype=np.float32),
            ],
            "action": [
                np.array([0.0, 0.0], dtype=np.float32),
                np.array([10.0, 100.0], dtype=np.float32),
                np.array([20.0, 200.0], dtype=np.float32),
            ],
            "task_index": [5, 5, 5],
        }
    )
    source_frame_float = np.array([0.0, 0.49, 1.2, 1.8, 2.0], dtype=np.float32)

    out = build_aligned_human_frame_table(
        source,
        episode_index=4,
        global_start_index=30,
        fps=20,
        source_frame_float=source_frame_float,
        target_robot_episode=12,
        method="unit_test",
    )

    assert len(out) == 5
    np.testing.assert_allclose(
        out["timestamp"].to_numpy(),
        np.array([0.0, 0.05, 0.1, 0.15, 0.2], dtype=np.float32),
    )
    assert out["alignment.source_frame_nearest"].tolist() == [0, 0, 1, 2, 2]
    assert out["alignment.has_real_image_start"].tolist() == [True, False, True, True, False]
    assert out["alignment.target_robot_episode"].tolist() == [12, 12, 12, 12, 12]
    np.testing.assert_allclose(
        np.stack(out["action"]),
        np.array(
            [
                [0.0, 0.0],
                [4.9, 49.0],
                [12.0, 120.0],
                [18.0, 180.0],
                [20.0, 200.0],
            ],
            dtype=np.float32,
        ),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.stack(out["observation.state"]),
        np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [4.9, 49.0],
                [12.0, 120.0],
                [18.0, 180.0],
            ],
            dtype=np.float32,
        ),
        rtol=1e-6,
        atol=1e-6,
    )


def test_select_target_robot_for_mvm_prefers_nearest_non_shorter_robot():
    robots = [
        EpisodeRecord(episode_index=1, source_type="robot", coarse_task="pick", length=189, task_index=0),
        EpisodeRecord(episode_index=2, source_type="robot", coarse_task="pick", length=210, task_index=0),
        EpisodeRecord(episode_index=3, source_type="robot", coarse_task="pick", length=230, task_index=0),
    ]

    target = select_target_robot(
        human_len=191,
        robot_records=robots,
        rng=np.random.default_rng(0),
        max_stretch=4.0,
        template_mode="nearest_length",
        method="mvm10",
    )

    assert target.episode_index == 2


def test_resample_actions_with_pose_slerp_keeps_rot6d_on_so3():
    r0 = np.eye(3, dtype=np.float64)
    r1 = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    actions = np.zeros((2, 20), dtype=np.float32)
    actions[0, 10:13] = [0.0, 0.0, 0.0]
    actions[1, 10:13] = [10.0, 0.0, 0.0]
    actions[0, 13:19] = matrix_to_rotation_6d(r0)
    actions[1, 13:19] = matrix_to_rotation_6d(r1)
    actions[:, 19] = [0.0, 1.0]

    out = resample_actions_with_pose_slerp(
        actions,
        source_frame_float=np.array([0.0, 0.5, 1.0], dtype=np.float32),
        pose_slices=((0, 9), (10, 19)),
    )

    np.testing.assert_allclose(out[:, 10:13], np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out[:, 19], np.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(rotation_6d_to_matrix(out[0, 13:19]), r0, atol=1e-6)
    np.testing.assert_allclose(rotation_6d_to_matrix(out[2, 13:19]), r1, atol=1e-6)

    middle_rot = rotation_6d_to_matrix(out[1, 13:19])
    np.testing.assert_allclose(middle_rot.T @ middle_rot, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(middle_rot), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        middle_rot,
        np.array(
            [
                [np.sqrt(0.5), -np.sqrt(0.5), 0.0],
                [np.sqrt(0.5), np.sqrt(0.5), 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        atol=1e-6,
    )
