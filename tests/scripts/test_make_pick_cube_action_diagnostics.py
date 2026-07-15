import importlib.util
import sys
from pathlib import Path

import numpy as np


def load_module():
    script_path = (
        Path(__file__).resolve().parents[2]
        / "claude"
        / "ph2d"
        / "make_pick_cube_action_diagnostics.py"
    )
    spec = importlib.util.spec_from_file_location("make_pick_cube_action_diagnostics", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_build_segment_spans_cover_episode():
    module = load_module()
    segments = [
        {"start": 0, "subtask": "approach the cube"},
        {"start": 10, "subtask": "pick up the cube"},
    ]

    spans = module.build_segment_spans(segments, episode_length=20)

    assert spans == [
        (0, 10, "approach the cube"),
        (10, 20, "pick up the cube"),
    ]


def test_build_segment_spans_adds_unlabeled_prefix():
    module = load_module()
    segments = [{"start": 5, "subtask": "approach the cube"}]

    spans = module.build_segment_spans(segments, episode_length=12)

    assert spans == [
        (0, 5, "unlabeled"),
        (5, 12, "approach the cube"),
    ]


def test_right_hand_ee_delta_reconstructs_absolute_pose():
    module = load_module()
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
    p_action = np.array([1.5, 1.0, 3.25], dtype=np.float64)

    state = np.zeros((1, 20), dtype=np.float64)
    action = np.zeros((1, 20), dtype=np.float64)
    state[0, 10:13] = p_state
    state[0, 13:19] = module.matrix_to_rotation_6d_np(r_state)
    state[0, 19] = 0.2
    action[0, 10:13] = p_action
    action[0, 13:19] = module.matrix_to_rotation_6d_np(r_action)
    action[0, 19] = 0.7

    delta = module.compute_hand_ee_delta(state, action, hand="right")
    recon = module.reconstruct_hand_action_from_delta(state, delta, hand="right")

    np.testing.assert_allclose(delta[0, :3], p_action - p_state)
    np.testing.assert_allclose(delta[0, 3:9], module.matrix_to_rotation_6d_np(r_delta), atol=1e-6)
    np.testing.assert_allclose(delta[0, 9], 0.7)
    np.testing.assert_allclose(recon[0, :3], p_action, atol=1e-6)
    np.testing.assert_allclose(recon[0, 3:9], action[0, 13:19], atol=1e-6)
    np.testing.assert_allclose(recon[0, 9], 0.7)
