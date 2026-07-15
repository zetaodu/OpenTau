#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


MODULE_PATH = Path("/data/OpenTau/claude/robocasa/smoke_gr1_env.py")


def load_module():
    spec = importlib.util.spec_from_file_location("smoke_gr1_env", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_obs_image_key_accepts_camera_name_or_obs_key():
    mod = load_module()

    assert mod._obs_image_key("robot0_agentview_left") == "robot0_agentview_left_image"
    assert mod._obs_image_key("robot0_agentview_left_image") == "robot0_agentview_left_image"


def test_video_frame_from_obs_tiles_multiple_cameras_horizontally():
    mod = load_module()
    obs = {
        "left_image": np.full((2, 3, 3), 10, dtype=np.uint8),
        "right_image": np.full((2, 3, 3), 200, dtype=np.uint8),
    }

    frame = mod._video_frame_from_obs(obs, ["left", "right"])

    assert frame.shape == (2, 6, 3)
    assert np.all(frame[:, :3, :] == 10)
    assert np.all(frame[:, 3:, :] == 200)


def test_video_frame_from_obs_rejects_missing_camera():
    mod = load_module()

    with pytest.raises(KeyError, match="missing"):
        mod._video_frame_from_obs({"left_image": np.zeros((2, 3, 3), dtype=np.uint8)}, ["missing"])
