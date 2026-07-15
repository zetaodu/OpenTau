from __future__ import annotations

import numpy as np

from opentau.scripts.prepare_delta_action_stats import (
    _compute_delta_action_chunks,
    _episode_parquet_path,
    _feature_stats,
    _matrix_to_rotation_6d_np,
    _parse_delta_mask,
    _parse_pose_slices,
)


def test_parse_delta_mask_accepts_binary_csv():
    assert _parse_delta_mask("1,0,true,false,yes,no") == [True, False, True, False, True, False]


def test_parse_pose_slices_accepts_colon_ranges():
    assert _parse_pose_slices("0:9,10:19") == [(0, 9), (10, 19)]


def test_compute_delta_action_chunks_subtracts_current_state_from_each_valid_future_action():
    states = np.array(
        [
            [1.0, 10.0, 100.0],
            [2.0, 20.0, 200.0],
            [3.0, 30.0, 300.0],
        ],
        dtype=np.float32,
    )
    actions = np.array(
        [
            [2.0, 11.0, 101.0],
            [3.0, 21.0, 201.0],
            [4.0, 31.0, 301.0],
        ],
        dtype=np.float32,
    )

    chunks = _compute_delta_action_chunks(
        states=states,
        actions=actions,
        chunk_size=2,
        delta_mask=[True, False, True],
    )

    np.testing.assert_allclose(
        chunks,
        np.array(
            [
                [1.0, 11.0, 1.0],
                [2.0, 21.0, 101.0],
                [1.0, 21.0, 1.0],
                [2.0, 31.0, 101.0],
                [1.0, 31.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )


def test_compute_delta_action_chunks_can_restrict_start_indices():
    states = np.array(
        [
            [0.0],
            [10.0],
            [20.0],
            [30.0],
        ],
        dtype=np.float32,
    )
    actions = np.array(
        [
            [1.0],
            [11.0],
            [21.0],
            [31.0],
        ],
        dtype=np.float32,
    )

    chunks = _compute_delta_action_chunks(
        states=states,
        actions=actions,
        chunk_size=2,
        delta_mask=None,
        start_indices=np.array([0, 2]),
    )

    np.testing.assert_allclose(
        chunks,
        np.array(
            [
                [1.0],
                [11.0],
                [1.0],
                [11.0],
            ],
            dtype=np.float32,
        ),
    )


def test_feature_stats_matches_lerobot_episode_stats_shape():
    data = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]], dtype=np.float32)

    stats = _feature_stats(data)

    np.testing.assert_allclose(stats["min"], np.array([1.0, 2.0]))
    np.testing.assert_allclose(stats["max"], np.array([5.0, 10.0]))
    np.testing.assert_allclose(stats["mean"], np.array([3.0, 6.0]))
    np.testing.assert_allclose(stats["std"], np.std(data, axis=0))
    np.testing.assert_array_equal(stats["count"], np.array([3]))


def test_episode_parquet_path_supports_lerobot_v21_chunk_index_template(tmp_path):
    parquet_path = tmp_path / "data" / "chunk-001" / "episode_001234.parquet"
    parquet_path.parent.mkdir(parents=True)
    parquet_path.touch()

    resolved = _episode_parquet_path(
        tmp_path,
        {
            "chunks_size": 1000,
            "data_path": "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
        },
        1234,
    )

    assert resolved == parquet_path


def test_compute_delta_action_chunks_ee_delta_uses_world_xyz_delta_and_relative_rot6d():
    r_state = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    r_delta = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_action = r_state @ r_delta
    p_state = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    world_delta = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p_action = p_state + world_delta
    state_pose = np.concatenate([p_state, _matrix_to_rotation_6d_np(r_state), [0.2]])
    action_pose = np.concatenate([p_action, _matrix_to_rotation_6d_np(r_action), [0.7]])

    chunks = _compute_delta_action_chunks(
        states=np.stack([state_pose, state_pose]),
        actions=np.stack([action_pose, action_pose]),
        chunk_size=2,
        delta_mask=None,
        delta_mode="ee_delta",
        pose_slices=[(0, 9)],
    )

    expected_pose = np.concatenate([world_delta, _matrix_to_rotation_6d_np(r_delta), [0.7]])
    np.testing.assert_allclose(chunks[0], expected_pose, atol=1e-6)
    np.testing.assert_allclose(chunks[1], expected_pose, atol=1e-6)
