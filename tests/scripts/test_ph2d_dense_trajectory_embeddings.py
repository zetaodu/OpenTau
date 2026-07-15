import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace


def load_module():
    script_path = Path(__file__).resolve().parents[2] / "claude" / "ph2d" / "extract_dense_trajectory_embeddings.py"
    spec = importlib.util.spec_from_file_location("extract_dense_trajectory_embeddings", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_select_episode_trajectories_prefers_long_episodes_per_source():
    module = load_module()
    reader = SimpleNamespace(
        global_to_local=[
            (1, 0, "task", "human", "human_avp", "task", "pick_cube"),
            (1, 1, "task", "human", "human_avp", "task", "pick_cube"),
            (2, 0, "task", "human", "human_avp", "task", "pick_cube"),
            (2, 1, "task", "human", "human_avp", "task", "pick_cube"),
            (2, 2, "task", "human", "human_avp", "task", "pick_cube"),
            (10, 0, "task", "robot", "h1", "task", "pick_cube"),
            (10, 1, "task", "robot", "h1", "task", "pick_cube"),
            (10, 2, "task", "robot", "h1", "task", "pick_cube"),
            (10, 3, "task", "robot", "h1", "task", "pick_cube"),
            (11, 0, "task", "robot", "h1", "task", "pick_cube"),
        ]
    )

    trajectories = module.select_episode_trajectories(reader, max_episodes_per_source=1, min_frames=2)

    assert [(t.source, t.episode_index, t.length) for t in trajectories] == [
        ("human", 2, 3),
        ("robot", 10, 4),
    ]


def test_uniform_frame_indices_includes_endpoints_and_unique_values():
    module = load_module()

    assert module.uniform_frame_indices(length=100, frames_per_episode=6) == [0, 20, 40, 59, 79, 99]
    assert module.uniform_frame_indices(length=3, frames_per_episode=8) == [0, 1, 2]
