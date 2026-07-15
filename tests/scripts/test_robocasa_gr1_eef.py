#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path("/data/OpenTau/claude/robocasa/gr1_eef.py")


def load_module():
    spec = importlib.util.spec_from_file_location("gr1_eef", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_canonical_eef_vector_is_20d_and_finite():
    mod = load_module()
    vec = mod.canonical_eef_vector(
        left_xyz=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        left_rot_matrix=np.eye(3, dtype=np.float64),
        left_gripper=0.25,
        right_xyz=np.array([4.0, 5.0, 6.0], dtype=np.float64),
        right_rot_matrix=np.eye(3, dtype=np.float64),
        right_gripper=0.75,
    )
    assert vec.shape == (20,)
    assert np.isfinite(vec).all()
    assert vec[0:3].tolist() == [1.0, 2.0, 3.0]
    assert vec[9] == 0.25
    assert vec[10:13].tolist() == [4.0, 5.0, 6.0]
    assert vec[19] == 0.75


def test_rot6d_roundtrip_from_identity_is_valid_rotation():
    mod = load_module()
    rot6d = mod.matrix_to_rot6d(np.eye(3, dtype=np.float64))
    matrix = mod.rot6d_to_matrix(rot6d)
    assert rot6d.shape == (6,)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)


def test_quat_xyzw_to_matrix_rotates_x_to_y_for_z_quarter_turn():
    mod = load_module()
    angle = np.pi / 2.0
    quat_xyzw = np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)])
    matrix = mod.quat_xyzw_to_matrix(quat_xyzw)
    rotated_x = matrix @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(rotated_x, np.array([0.0, 1.0, 0.0]), atol=1e-6)


def test_next_step_targets_shift_and_repeat_last_frame():
    mod = load_module()
    states = np.arange(5 * 20, dtype=np.float32).reshape(5, 20)
    actions = mod.next_step_targets(states)
    assert actions.shape == states.shape
    assert np.array_equal(actions[0], states[1])
    assert np.array_equal(actions[3], states[4])
    assert np.array_equal(actions[4], states[4])

