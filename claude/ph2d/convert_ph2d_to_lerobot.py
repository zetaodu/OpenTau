#!/usr/bin/env python3
"""
PH2D (Human-as-Robot) 数据集 → LeRobot 格式转换脚本
=====================================================

背景:
    PH2D 数据集来自 Apple Vision Pro 采集的人体双手操作数据。
    原始数据为 128 维向量（包含头部、双手关键点、双手腕部、机器人关节角等），
    本脚本将其转换为 LeRobot 兼容的 20 维格式（与 ALOHA / Quest 数据集对齐），
    以便统一训练流程。

转换流程 (两遍处理):
    第一遍: 扫描所有 episode，统计左右手 gripper（拇指尖到中指尖距离）的全局 min/max
    第二遍: 逐 episode 提取 20 维 state/action + 解码图像，写入 LeRobot 数据集

坐标系转换:
    PH2D 原始数据在 Apple Vision Pro 头部相对坐标系:
        X 前, Y 左, Z 上
    目标坐标系为 OpenCV 相机坐标系 (与 ALOHA/Quest 对齐):
        X 右, Y 下, Z 前
    变换矩阵 (--swap yzx --flip xy):
        camera_X(右) = -raw_Y    (左→右, 取反)
        camera_Y(下) = -raw_Z    (上→下, 取反)
        camera_Z(前) =  raw_X    (前→前, 不变)
        T = [[0,-1,0],[0,0,-1],[1,0,0]]

rot6d 约定:
    PH2D 原始数据使用 pytorch3d row-major 约定 (rotation matrix 的前两行)。
    本脚本统一使用 pytorch3d 进行 rot6d ↔ rotation matrix 的转换。

20 维输出格式 (OpenCV 相机坐标系):
    [0:3]   左手腕 xyz (3)
    [3:9]   左手腕 rot6d (6)
    [9]     左手 gripper (1)，归一化到 [0, 1]
    [10:13] 右手腕 xyz (3)
    [13:19] 右手腕 rot6d (6)
    [19]    右手 gripper (1)，归一化到 [0, 1]

用法:
    # 单任务测试
    python utils/PH2D/convert_ph2d_to_lerobot.py \
        --input-dir /media/duzt/Expansion/duzt/PH2D \
        --output-dir /media/duzt/Expansion/duzt/ph2d_lerobot \
        --repo-id duzetao/ph2d_test \
        --task-filter \
            "104-lars-grasping_2024-11-08_15-23-40" \
            "113-picking-blackcube-human_2024-11-13_22-09-05" \
        --fps 30

    # 全量转换
    python utils/PH2D/convert_ph2d_to_lerobot.py \
        --input-dir /media/duzt/Expansion/duzt/PH2D \
        --output-dir /media/duzt/Expansion/duzt/ph2d_lerobot \
        --repo-id duzetao/ph2d_20dim \
        --fps 30
"""

import gc
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import torch
import tyro
from tqdm import tqdm
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_rotation_6d

# PH2D (X前Y左Z上) → OpenCV (X右Y下Z前) 变换矩阵
T_PH2D_TO_OPENCV = np.array([
    [ 0., -1.,  0.],
    [ 0.,  0., -1.],
    [ 1.,  0.,  0.],
], dtype=np.float32)


# ============================================================================
# PH2D 128 维向量的内存布局 (来自 hdt/constants.py)
# ============================================================================
#
#   索引范围        内容                        维度    说明
#   ─────────────────────────────────────────────────────────────────────
#   [0   : 9  ]     头部 EEF                    9       xyz(3) + rot6d(6)
#   [9   : 10 ]     (空位/padding)              1
#   [10  : 28 ]     左手关键点                  18      6 个关键点 × 3 (xyz)
#   [28  : 30 ]     (空位/padding)              2
#   [30  : 39 ]     右手腕 EEF                  9       xyz(3) + rot6d(6)
#   [39  : 40 ]     (空位/padding)              1
#   [40  : 58 ]     右手关键点                  18      6 个关键点 × 3 (xyz)
#   [58  : 80 ]     (空位/padding)              22
#   [80  : 89 ]     左手腕 EEF                  9       xyz(3) + rot6d(6)
#   [89  : 100]     (空位/padding)              11
#   [100 : 126]     机器人关节角 (qpos)         26      H1 机器人 26 自由度
#   [126 : 128]     (空位/padding)              2
#   ─────────────────────────────────────────────────────────────────────
#
# 6 个手部关键点顺序: wrist/palm, thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip
# Gripper = ||thumb_tip - middle_tip||，左右手分别 min-max 归一化
# ============================================================================


# ============================================================================
# 20 维状态/动作的各维度名称
# ============================================================================
STATE_20_NAMES = [
    "left_x", "left_y", "left_z",                  # [0:3]   左手腕位置
    "left_rot6d_0", "left_rot6d_1", "left_rot6d_2", # [3:6]   左手腕旋转
    "left_rot6d_3", "left_rot6d_4", "left_rot6d_5", # [6:9]
    "left_gripper",                                  # [9]     左手 gripper
    "right_x", "right_y", "right_z",                # [10:13] 右手腕位置
    "right_rot6d_0", "right_rot6d_1", "right_rot6d_2", # [13:16]
    "right_rot6d_3", "right_rot6d_4", "right_rot6d_5", # [16:19]
    "right_gripper",                                 # [19]    右手 gripper
]


HUMAN_EMBODIMENTS = ("human_avp", "human_zed")
ROBOT_EMBODIMENTS = (
    "h1_inspire",
    "h1_2_inspire_cmu",
    "h1_inspire_sim",
    "h1_2_inspire_sim",
    "gr1_inspire_sim",
)
PH2D_EPISODE_SOURCES_FILENAME = "ph2d_episode_sources.json"


# ============================================================================
# 数据处理函数
# ============================================================================

def transform_xyz_rot6d_to_opencv(xyz: np.ndarray, rot6d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将 xyz + rot6d 从 PH2D 头部坐标系转换到 OpenCV 相机坐标系。

    PH2D: X前, Y左, Z上
    OpenCV: X右, Y下, Z前
    变换: T = [[0,-1,0],[0,0,-1],[1,0,0]]
    """
    new_xyz = (T_PH2D_TO_OPENCV @ xyz).astype(np.float32)

    # 用 pytorch3d 解码 rot6d → 3x3 rotation matrix (row-major 约定)
    rot6d_t = torch.from_numpy(rot6d).float().unsqueeze(0)  # (1, 6)
    R = rotation_6d_to_matrix(rot6d_t)[0].numpy()           # (3, 3)

    # 对旋转矩阵施加坐标变换: R_new = T @ R @ T^{-1}
    T_inv = T_PH2D_TO_OPENCV.T  # 正交矩阵, 逆 = 转置
    new_R = T_PH2D_TO_OPENCV @ R @ T_inv

    # 用 pytorch3d 编码回 rot6d
    new_R_t = torch.from_numpy(new_R).float().unsqueeze(0)  # (1, 3, 3)
    new_rot6d = matrix_to_rotation_6d(new_R_t)[0].numpy()   # (6,)

    return new_xyz, new_rot6d.astype(np.float32)


def extract_20dim_from_128(data_128: np.ndarray, gripper_stats: dict) -> np.ndarray:
    """从 128 维 PH2D 向量中提取 20 维 state/action，并转换到 OpenCV 相机坐标系。"""
    # 左手腕 EEF [80:89]: xyz(3) + rot6d(6)，原始在 PH2D 头部坐标系
    left_xyz, left_rot6d = transform_xyz_rot6d_to_opencv(data_128[80:83], data_128[83:89])
    # 左手 gripper: thumb_tip [13:16] vs middle_tip [19:22]
    left_dist = np.linalg.norm(data_128[13:16] - data_128[19:22])
    left_gripper = np.clip(
        (left_dist - gripper_stats['left_min']) / (gripper_stats['left_max'] - gripper_stats['left_min']),
        0.0, 1.0
    )

    # 右手腕 EEF [30:39]: xyz(3) + rot6d(6)，原始在 PH2D 头部坐标系
    right_xyz, right_rot6d = transform_xyz_rot6d_to_opencv(data_128[30:33], data_128[33:39])
    # 右手 gripper: thumb_tip [43:46] vs middle_tip [49:52]
    right_dist = np.linalg.norm(data_128[43:46] - data_128[49:52])
    right_gripper = np.clip(
        (right_dist - gripper_stats['right_min']) / (gripper_stats['right_max'] - gripper_stats['right_min']),
        0.0, 1.0
    )

    return np.concatenate([
        left_xyz, left_rot6d, [left_gripper],
        right_xyz, right_rot6d, [right_gripper],
    ]).astype(np.float32)


def compute_gripper_stats(hdf_paths: list[Path]) -> dict[str, float]:
    """第一遍扫描: 计算左右手 gripper 距离的全局 min/max。"""
    left_dists, right_dists = [], []
    for hdf_path in tqdm(hdf_paths, desc="Computing gripper stats"):
        try:
            with h5py.File(hdf_path, 'r') as f:
                state = f['observation.state'][()]  # (T, 128)
                left_dists.extend(np.linalg.norm(state[:, 13:16] - state[:, 19:22], axis=1))
                right_dists.extend(np.linalg.norm(state[:, 43:46] - state[:, 49:52], axis=1))
        except Exception as e:
            print(f"Warning: {hdf_path}: {e}")
    stats = {
        'left_min': float(np.min(left_dists)), 'left_max': float(np.max(left_dists)),
        'right_min': float(np.min(right_dists)), 'right_max': float(np.max(right_dists)),
    }
    print(f"  Left:  min={stats['left_min']:.4f}, max={stats['left_max']:.4f}")
    print(f"  Right: min={stats['right_min']:.4f}, max={stats['right_max']:.4f}")
    return stats


def decode_jpeg(compressed_data: np.ndarray, target_size: tuple[int, int] | None = None, tag: str = "") -> np.ndarray:
    """解码 JPEG 压缩图像 -> (H, W, 3) RGB uint8

    Args:
        compressed_data: JPEG 压缩数据
        target_size: 目标尺寸 (width, height)，如果当前尺寸不匹配则 resize
        tag: 用于打印的标签 (如 "left"/"right")
    """
    img = cv2.imdecode(compressed_data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode JPEG")

    # PH2D processed HDF5 files were produced by encoding RGB arrays directly
    # with cv2.imencode. cv2.imdecode therefore returns numeric RGB values for
    # this dataset, even though OpenCV convention names the array BGR.

    if target_size is not None:
        h, w = img.shape[:2]
        target_w, target_h = target_size
        if (w, h) != (target_w, target_h):
            print(f"  [resize {tag}] {w}x{h} -> {target_w}x{target_h}")
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

    return img


def get_task_name_from_path(hdf_path: Path) -> str:
    """任务名 = HDF5 文件所在的父文件夹名"""
    return hdf_path.parent.name


def classify_source_type(embodiment: str | None) -> str:
    """根据 PH2D embodiment 区分 human / robot / unknown。"""
    if not embodiment:
        return "unknown"
    if embodiment in HUMAN_EMBODIMENTS:
        return "human"
    if embodiment in ROBOT_EMBODIMENTS:
        return "robot"
    if str(embodiment).startswith("human_"):
        return "human"
    return "robot"


def build_episode_source_record(
    episode_index: int,
    hdf_path: Path,
    embodiment: str | None,
    description: str | None,
    task_label: str,
    num_frames: int,
) -> dict[str, Any]:
    """构造单个 PH2D episode 的来源记录，保存到 meta/ph2d_episode_sources.json。"""
    embodiment = "" if embodiment is None else str(embodiment)
    description = "" if description is None else str(description)
    return {
        "episode_index": int(episode_index),
        "source_type": classify_source_type(embodiment),
        "embodiment": embodiment,
        "task_folder": get_task_name_from_path(hdf_path),
        "hdf5_path": str(hdf_path),
        "description": description,
        "task_label": str(task_label),
        "num_frames": int(num_frames),
    }


def build_episode_sources_payload(records: list[dict[str, Any]]) -> dict[str, Any]:
    """构造 PH2D episode 来源索引文件内容。"""
    return {
        "version": 1,
        "source_type_rule": {
            "human": list(HUMAN_EMBODIMENTS),
            "robot": list(ROBOT_EMBODIMENTS),
        },
        "episodes": records,
    }


def write_episode_sources(meta_dir: Path, records: list[dict[str, Any]]) -> Path:
    """写入 PH2D episode 来源索引 JSON。"""
    out_path = meta_dir / PH2D_EPISODE_SOURCES_FILENAME
    with open(out_path, "w") as f:
        json.dump(build_episode_sources_payload(records), f, indent=2)
    return out_path


# ============================================================================
# HDF5 文件发现与过滤
# ============================================================================

def find_hdf5_files(
    input_dir: Path,
    task_filter: list[str] | None = None,
    embodiment_filter: list[str] | None = None,
) -> list[Path]:
    """递归查找 processed_episode_*.hdf5 文件，支持按任务文件夹名和 embodiment 过滤。"""
    hdf_paths = []
    for hdf_path in input_dir.rglob("processed_episode_*.hdf5"):
        # 按文件夹名过滤（快，不需要打开文件）
        if task_filter and get_task_name_from_path(hdf_path) not in task_filter:
            continue
        # 按 embodiment 过滤（需要打开文件读 attrs）
        if embodiment_filter:
            try:
                with h5py.File(hdf_path, 'r') as f:
                    if f.attrs.get('embodiment', '') not in embodiment_filter:
                        continue
            except Exception as e:
                print(f"Warning: {hdf_path}: {e}")
                continue
        hdf_paths.append(hdf_path)
    print(f"Found {len(hdf_paths)} HDF5 files")
    return sorted(hdf_paths)


def detect_image_size(hdf_path: Path) -> tuple[int, int]:
    """从第一帧图像探测 (width, height)"""
    with h5py.File(hdf_path, 'r') as f:
        img = cv2.imdecode(f['observation.image.left'][0], cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
    print(f"Detected image size: {w}x{h}")
    return (w, h)


# ============================================================================
# LeRobot 数据集创建 (dtype="video", 编码为 MP4)
# ============================================================================

def create_empty_dataset(
    repo_id: str,
    output_dir: Path,
    fps: int,
    image_size: tuple[int, int],
) -> LeRobotDataset:
    """
    创建空的 LeRobotDataset。

    使用 dtype="video" + use_videos=True，每个 episode 的图像帧
    会在 save_episode() 时编码为 MP4 视频文件，大幅减少文件数量和存储空间。
    """
    root_path = output_dir / repo_id
    if root_path.exists():
        shutil.rmtree(root_path)

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (20,),
            "names": [STATE_20_NAMES],
        },
        "action": {
            "dtype": "float32",
            "shape": (20,),
            "names": [STATE_20_NAMES],
        },
        "observation.images.left": {
            "dtype": "video",
            "shape": (3, image_size[1], image_size[0]),
            "names": ["channels", "height", "width"],
        },
        "observation.images.right": {
            "dtype": "video",
            "shape": (3, image_size[1], image_size[0]),
            "names": ["channels", "height", "width"],
        },
    }

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type="human_hand",
        features=features,
        use_videos=True,
        video_backend="pyav",
        tolerance_s=0.0001,
        image_writer_processes=4,
        image_writer_threads=4,
        root=root_path,
    )


# ============================================================================
# 主转换流程
# ============================================================================

def main(
    input_dir: Path,
    output_dir: Path,
    repo_id: str,
    task_filter: list[str] | None = None,
    embodiment_filter: list[str] | None = None,
    image_size: tuple[int, int] | None = None,
    fps: int = 30,
):
    """
    PH2D → LeRobot 主转换入口。

    Args:
        input_dir: PH2D 数据集根目录 (如 /mnt/nas/PH2D)
        output_dir: LeRobot 数据集输出目录
        repo_id: 数据集 ID (如 duzetao/ph2d_test)
        task_filter: 按文件夹名过滤任务
        embodiment_filter: 按 embodiment 属性过滤 (如 ["human_avp"])
        image_size: 输出图像尺寸 (width, height)，None 则自动探测
        fps: 输出帧率，默认 30
    """
    print("=" * 60)
    print("PH2D -> LeRobot (128 dim -> 20 dim)")
    print("=" * 60)
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir / repo_id}")
    print(f"FPS: {fps}")

    # ---- Step 1: 查找 HDF5 文件 ----
    hdf_paths = find_hdf5_files(input_dir, task_filter, embodiment_filter)
    if not hdf_paths:
        print("No HDF5 files found. Exiting.")
        return

    # ---- Step 2: 自动探测图像尺寸 ----
    if image_size is None:
        image_size = detect_image_size(hdf_paths[0])

    # ---- Step 3: 第一遍 - 计算 gripper 统计量 ----
    print("\nPass 1: Computing gripper statistics...")
    gripper_stats = compute_gripper_stats(hdf_paths)

    # ---- Step 4: 创建空数据集（会 rmtree 输出目录，所以必须先创建再写文件）----
    print("\nCreating LeRobot dataset...")
    dataset = create_empty_dataset(repo_id, output_dir, fps, image_size)

    # 保存 gripper_stats 供后续参考（放在 create 之后，避免被 rmtree 删掉）
    stats_path = output_dir / repo_id / "meta"
    stats_path.mkdir(parents=True, exist_ok=True)
    with open(stats_path / "gripper_stats.json", "w") as f:
        json.dump(gripper_stats, f, indent=2)

    # ---- Step 5: 第二遍 - 逐 episode 转换 ----
    print("\nPass 2: Converting episodes...")
    saved_ep_count = 0
    episode_sources = []

    for hdf_path in tqdm(hdf_paths, desc="Converting"):

        with h5py.File(hdf_path, 'r') as f:
            state_128 = f['observation.state'][()]     # (T, 128)
            action_128 = f['action'][()]               # (T, 128)
            img_left = f['observation.image.left'][()]  # (T, N) JPEG
            img_right = f['observation.image.right'][()] # (T, N) JPEG
            description = f.attrs.get('description', '')
            embodiment = f.attrs.get('embodiment', '')

        T = len(state_128)
        task_label = description or get_task_name_from_path(hdf_path)

        # 提取 20 维 state
        states = np.zeros((T, 20), dtype=np.float32)
        for i in range(T):
            states[i] = extract_20dim_from_128(state_128[i], gripper_stats)

        # action = 128 维 action 也提取 20 维
        actions = np.zeros((T, 20), dtype=np.float32)
        for i in range(T):
            actions[i] = extract_20dim_from_128(action_128[i], gripper_stats)

        # 逐帧写入 dataset（与 Quest 脚本完全对齐）
        for i in range(T):
            frame = {
                "observation.state": states[i],
                "action": actions[i],
                "task": task_label,
            }
            # 解码图像，传入 (H, W, 3) numpy RGB，统一 resize 到 image_size
            frame["observation.images.left"] = decode_jpeg(img_left[i], target_size=image_size, tag="left")
            frame["observation.images.right"] = decode_jpeg(img_right[i], target_size=image_size, tag="right")

            dataset.add_frame(frame)
            del frame

        dataset.save_episode()
        episode_sources.append(build_episode_source_record(
            episode_index=saved_ep_count,
            hdf_path=hdf_path,
            embodiment=embodiment,
            description=description,
            task_label=task_label,
            num_frames=T,
        ))
        saved_ep_count += 1
        del state_128, action_128, img_left, img_right, states, actions
        gc.collect()



    # ---- Step 6: 完成 ----
    dataset.finalize()
    episode_sources_path = write_episode_sources(stats_path, episode_sources)
    print(f"\nConversion complete: {output_dir / repo_id}")
    print(f"  Saved episodes: {saved_ep_count}")
    print(f"  Total frames: {dataset.meta.total_frames}")
    print(f"  Image size: {image_size[0]}x{image_size[1]}")
    print(f"  Gripper stats saved: {stats_path / 'gripper_stats.json'}")
    print(f"  Episode sources saved: {episode_sources_path}")


if __name__ == "__main__":
    tyro.cli(main)
