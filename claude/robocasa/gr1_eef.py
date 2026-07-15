#!/usr/bin/env python3
"""Canonical 20D GR1 EEF helpers for RoboCasa -> OpenTau conversion."""

from __future__ import annotations

import re
from typing import Any

import numpy as np


GR1_EEF_DIM = 20
GR1_EEF_POSE_SLICES = [(0, 9), (10, 19)]
GR1_EEF_FEATURE_NAMES = [
    "left_x",
    "left_y",
    "left_z",
    "left_rot6d_0",
    "left_rot6d_1",
    "left_rot6d_2",
    "left_rot6d_3",
    "left_rot6d_4",
    "left_rot6d_5",
    "left_gripper",
    "right_x",
    "right_y",
    "right_z",
    "right_rot6d_0",
    "right_rot6d_1",
    "right_rot6d_2",
    "right_rot6d_3",
    "right_rot6d_4",
    "right_rot6d_5",
    "right_gripper",
]


def _as_float_array(value: Any, *, shape: tuple[int, ...] | None = None, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """Return OpenTau-compatible rot6d from a 3x3 rotation matrix.

    This intentionally matches ``prepare_delta_action_stats._matrix_to_rotation_6d_np``:
    the first two matrix rows are flattened in C order.
    """
    matrix = _as_float_array(matrix, shape=(3, 3), name="matrix")
    return matrix[:2, :].reshape(6)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Convert OpenTau rot6d to a 3x3 rotation matrix."""
    rot6d = _as_float_array(rot6d, shape=(6,), name="rot6d")
    a1, a2 = rot6d[:3], rot6d[3:6]
    norm_a1 = np.linalg.norm(a1)
    if norm_a1 < 1e-12:
        raise ValueError("rot6d first basis vector has near-zero norm")
    b1 = a1 / norm_a1
    b2 = a2 - float(np.dot(b1, a2)) * b1
    norm_b2 = np.linalg.norm(b2)
    if norm_b2 < 1e-12:
        raise ValueError("rot6d second basis vector is degenerate")
    b2 = b2 / norm_b2
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-2)


def quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert a normalized-or-unnormalized WXYZ quaternion to a rotation matrix."""
    quat = _as_float_array(quat, shape=(4,), name="quat")
    norm = np.linalg.norm(quat)
    if norm < 1e-12:
        raise ValueError("quat has near-zero norm")
    w, x, y, z = quat / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert an XYZW quaternion to a rotation matrix."""
    quat = _as_float_array(quat, shape=(4,), name="quat")
    return quat_wxyz_to_matrix(np.array([quat[3], quat[0], quat[1], quat[2]], dtype=np.float64))


def canonical_eef_vector(
    *,
    left_xyz: np.ndarray,
    left_rot_matrix: np.ndarray,
    left_gripper: float,
    right_xyz: np.ndarray,
    right_rot_matrix: np.ndarray,
    right_gripper: float,
) -> np.ndarray:
    """Build the canonical 20D vector: left pose/gripper then right pose/gripper."""
    left_xyz = _as_float_array(left_xyz, shape=(3,), name="left_xyz")
    left_rot6d = matrix_to_rot6d(left_rot_matrix)
    right_xyz = _as_float_array(right_xyz, shape=(3,), name="right_xyz")
    right_rot6d = matrix_to_rot6d(right_rot_matrix)
    vector = np.concatenate(
        [
            left_xyz,
            left_rot6d,
            np.asarray([left_gripper], dtype=np.float64),
            right_xyz,
            right_rot6d,
            np.asarray([right_gripper], dtype=np.float64),
        ]
    )
    return validate_canonical_eef(vector)


def validate_canonical_eef(values: np.ndarray, name: str = "eef") -> np.ndarray:
    """Return ``values`` as float64 after validating the canonical final dim."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] != GR1_EEF_DIM:
        raise ValueError(f"{name} final dim must be {GR1_EEF_DIM}, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


def next_step_targets(states: np.ndarray) -> np.ndarray:
    """Use the next EEF state as the absolute action target, repeating the last row."""
    states = validate_canonical_eef(states, name="states")
    if states.ndim != 2:
        raise ValueError(f"states must be 2D, got shape {states.shape}")
    if len(states) == 0:
        return states.copy()
    targets = states.copy()
    if len(states) > 1:
        targets[:-1] = states[1:]
    targets[-1] = states[-1]
    return targets


def default_response_for_task(task_name: str) -> str:
    if task_name == "PickPlaceCounterToCabinet":
        return "pick the item from the counter and place it in the cabinet"
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", task_name).lower()
    return words.strip()

