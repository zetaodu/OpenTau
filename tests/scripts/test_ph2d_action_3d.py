import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_module():
    script_path = Path(__file__).resolve().parents[2] / "claude" / "ph2d" / "plot_pick_cube_actions_3d.py"
    spec = importlib.util.spec_from_file_location("plot_pick_cube_actions_3d", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_get_hand_slice_uses_right_hand_xyz_dims():
    module = load_module()

    assert module.get_hand_slice("left") == slice(0, 3)
    assert module.get_hand_slice("right") == slice(10, 13)


def test_compute_lag_distances_detects_next_state_action():
    module = load_module()
    state = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    action = np.array(
        [
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    distances = module.compute_lag_distances(state, action, lags=[0, 1, 2])

    assert distances[0] == 1.0
    assert distances[1] == 0.0
    assert distances[2] == 1.0


def test_summarize_episode_reports_best_lag_and_spans():
    module = load_module()
    state_full = np.zeros((4, 20), dtype=np.float32)
    action_full = np.zeros((4, 20), dtype=np.float32)
    state_full[:, 10:13] = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    action_full[:, 10:13] = np.array(
        [
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    row = module.summarize_episode(
        episode_index=7,
        source="human",
        embodiment="human_avp",
        hand="right",
        state_full=state_full,
        action_full=action_full,
        lags=[0, 1, 2],
    )

    assert row["episode_index"] == 7
    assert row["hand"] == "right"
    assert row["best_lag"] == 1
    assert row["best_lag_dist_mean"] == 0.0
    assert row["action_span_x"] == 3.0
    assert row["action_step_mean"] == 1.0


def test_select_episodes_balances_sources_by_length():
    module = load_module()
    manifest = pd.DataFrame(
        [
            {"episode_index": 1, "source_type": "human", "length": 10, "coarse_task": "pick_cube"},
            {"episode_index": 2, "source_type": "human", "length": 20, "coarse_task": "pick_cube"},
            {"episode_index": 3, "source_type": "robot", "length": 30, "coarse_task": "pick_cube"},
            {"episode_index": 4, "source_type": "robot", "length": 15, "coarse_task": "pick_cube"},
            {"episode_index": 5, "source_type": "robot", "length": 99, "coarse_task": "push"},
        ]
    )

    selected = module.select_episodes(manifest, coarse_task="pick_cube", sources=["human", "robot"], episodes_per_source=1)

    assert selected["episode_index"].tolist() == [2, 3]
