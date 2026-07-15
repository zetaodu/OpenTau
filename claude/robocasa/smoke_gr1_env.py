#!/usr/bin/env python3
"""Headless smoke test for RoboCasa GR1 environments.

This script intentionally avoids RoboCasa's interactive demo wrappers because
they import pynput and require an X server.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from opentau.utils.io_utils import write_video


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def _unwrap_env(env: Any) -> Any:
    current = env
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "robots") and hasattr(current, "sim"):
            return current
        for attr in ("env", "base_env", "_env"):
            if hasattr(current, attr):
                current = getattr(current, attr)
                break
        else:
            return current
    return current


def _shape_summary(obs: dict[str, Any]) -> dict[str, Any]:
    summary = {}
    for key, value in sorted(obs.items()):
        if hasattr(value, "shape"):
            summary[key] = {
                "shape": list(value.shape),
                "dtype": str(getattr(value, "dtype", type(value))),
            }
        else:
            summary[key] = {"type": type(value).__name__}
    return summary


def _eef_site_summary(base_env: Any) -> dict[str, Any]:
    if not getattr(base_env, "robots", None):
        return {}
    robot = base_env.robots[0]
    site_ids = getattr(robot, "eef_site_id", {})
    sim = getattr(base_env, "sim", None)
    summary = {}
    if isinstance(site_ids, dict):
        items = site_ids.items()
    else:
        items = [("eef", site_ids)]
    for arm, site_id in items:
        entry: dict[str, Any] = {"site_id": int(site_id)}
        if sim is not None:
            try:
                entry["site_xpos"] = np.asarray(sim.data.site_xpos[int(site_id)]).tolist()
            except Exception as exc:  # noqa: BLE001
                entry["site_xpos_error"] = repr(exc)
            try:
                entry["site_xmat"] = np.asarray(sim.data.site_xmat[int(site_id)]).reshape(3, 3).tolist()
            except Exception as exc:  # noqa: BLE001
                entry["site_xmat_error"] = repr(exc)
        summary[str(arm)] = entry
    return summary


def _obs_image_key(camera_or_key: str) -> str:
    return camera_or_key if camera_or_key.endswith("_image") else f"{camera_or_key}_image"


def _video_frame_from_obs(obs: dict[str, Any], cameras: list[str]) -> np.ndarray:
    frames = []
    for camera in cameras:
        key = _obs_image_key(camera)
        if key not in obs:
            raise KeyError(f"Camera image key {key!r} is missing from obs keys {sorted(obs.keys())}")
        frame = np.asarray(obs[key])
        if frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"Camera image key {key!r} must have shape (H, W, 3), got {frame.shape}")
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frames.append(frame)
    if not frames:
        raise ValueError("At least one video camera is required")
    heights = {frame.shape[0] for frame in frames}
    if len(heights) != 1:
        raise ValueError(f"Video camera heights must match, got {[frame.shape for frame in frames]}")
    return np.concatenate(frames, axis=1)


def _make_env(args: argparse.Namespace) -> Any:
    import robocasa  # noqa: F401  # registers RoboCasa envs with robosuite
    import robosuite
    from robosuite.controllers import load_composite_controller_config

    config = {
        "env_name": args.task,
        "robots": args.robot,
        "controller_configs": load_composite_controller_config(robot=args.robot),
        "translucent_robot": False,
    }
    env = robosuite.make(
        **config,
        has_renderer=False,
        has_offscreen_renderer=args.offscreen,
        render_camera=None,
        ignore_done=True,
        use_camera_obs=args.offscreen,
        camera_names=args.camera_names,
        camera_heights=args.camera_height,
        camera_widths=args.camera_width,
        control_freq=args.control_freq,
    )
    if args.layout is not None and args.style is not None and hasattr(env, "layout_and_style_ids"):
        env.layout_and_style_ids = [[int(args.layout), int(args.style)]]
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="PickPlaceCounterToCabinet")
    parser.add_argument("--robot", default="GR1FixedLowerBody")
    parser.add_argument("--layout", type=int, default=1)
    parser.add_argument("--style", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--control-freq", type=int, default=20)
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument(
        "--camera-names",
        nargs="+",
        default=[
            "robot0_agentview_left",
            "robot0_agentview_right",
            "robot0_eye_in_right_hand",
            "robot0_eye_in_left_hand",
        ],
    )
    parser.add_argument("--camera-height", type=int, default=224)
    parser.add_argument("--camera-width", type=int, default=224)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--video-path", type=Path, default=None)
    parser.add_argument(
        "--video-cameras",
        nargs="+",
        default=["robot0_agentview_left"],
        help="Camera names or obs image keys to save. Multiple cameras are tiled horizontally.",
    )
    parser.add_argument("--video-fps", type=float, default=20.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    env = _make_env(args)
    try:
        obs = env.reset()
        base_env = _unwrap_env(env)
        robot = base_env.robots[0] if getattr(base_env, "robots", None) else None
        zero_action = np.zeros(getattr(env, "action_dim"), dtype=np.float32)
        step_records = []
        video_frames = []
        if args.video_path is not None:
            video_frames.append(_video_frame_from_obs(obs, args.video_cameras))
        for _ in range(args.steps):
            obs, reward, done, info = env.step(zero_action)
            step_records.append({"reward": float(reward), "done": bool(done), "info_keys": sorted(info.keys())})
            if args.video_path is not None:
                video_frames.append(_video_frame_from_obs(obs, args.video_cameras))

        summary = {
            "task": args.task,
            "robot": args.robot,
            "layout": args.layout,
            "style": args.style,
            "action_dim": int(getattr(env, "action_dim")),
            "base_env_class": type(base_env).__name__,
            "robot_class": type(robot).__name__ if robot is not None else None,
            "robot_arms": list(getattr(robot, "arms", [])) if robot is not None else [],
            "robot_arm_type": getattr(robot, "arm_type", None) if robot is not None else None,
            "obs_keys": sorted(obs.keys()),
            "obs_shapes": _shape_summary(obs),
            "eef_sites": _eef_site_summary(base_env),
            "step_records": step_records,
            "video": {
                "path": str(args.video_path) if args.video_path is not None else None,
                "cameras": args.video_cameras if args.video_path is not None else [],
                "frames": len(video_frames),
                "fps": args.video_fps if args.video_path is not None else None,
            },
            "env_vars": {
                "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
                "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
            },
        }
        if args.video_path is not None:
            args.video_path.parent.mkdir(parents=True, exist_ok=True)
            write_video(args.video_path, video_frames, fps=args.video_fps)
        text = json.dumps(_jsonable(summary), indent=2, sort_keys=True)
        print(text)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(text + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
