"""
Extract VLM last-layer embeddings from PI05 model and visualize with t-SNE.

复现 h2r 论文 (Figure 5) 的 t-SNE 分析：
- 把 human/robot 数据通过 VLM backbone
pi05_base- 对 VLM 最后一层的前 N 个 output token 做 mean-pool，得到每条数据的 embedding
- 用 t-SNE 可视化，按 embodiment type 或 task 着色

核心思路：
  1. 从 parquet 文件读取 state/action/task_index
  2. 用 torchvision 从 mp4 视频解码图像帧
  3. 构造 policy 需要的 batch dict
  4. 通过 VLM backbone forward 提取 last-layer embeddings
  5. mean-pool → t-SNE 可视化

用法：
    cd /data/OpenTau
    source .venv/bin/activate  # 如果还没创建 venv 见 README

    # 单数据集 (仅 human)
    python claude/vis/extract_vlm_embeddings.py \
        --checkpoint /data/pi05_base \
        --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21_video \
        --source_label human \
        --num_samples 200 \
        --batch_size 4 \
        --output_dir outputs/tsne_analysis

    # 多数据集对比 (human + robot)
    python claude/vis/extract_vlm_embeddings.py \
        --checkpoint /data/pi05_base \
        --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21_video /path/to/robot_dataset \
        --source_label human robot \
        --num_samples 200 \
        --batch_size 4 \
        --output_dir outputs/tsne_human_vs_robot
"""

import argparse
import json
import logging
import os
import sys
import warnings
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Add OpenTau src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from opentau.configs.types import FeatureType, NormalizationMode, PolicyFeature
from opentau.datasets.standard_data_format_mapping import DATA_FEATURES_NAME_MAPPING
from opentau.policies.pi05.configuration_pi05 import PI05Config
from opentau.policies.pi05.modeling_pi05 import (
    PI05Policy,
    _apply_action_representation,
    _apply_pi05_input_ablations,
    make_att_2d_masks,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────
# 1. 数据读取 (直接读 parquet + video, 不依赖 LeRobotDataset)
# ──────────────────────────────────────────────────

class SimpleDatasetReader:
    """直接从 LeRobot v2.1 格式的本地目录读取数据。

    目录结构:
        root/
        ├── data/chunk-000/episode_000000.parquet ...
        ├── meta/info.json, tasks.jsonl, episodes.jsonl
        └── videos/chunk-000/{video_key}/episode_000000.mp4 ...
    """

    def __init__(
        self,
        root: str,
        repo_id: str | None = None,
        episode_sources_path: str | None = None,
        manifest_path: str | None = None,
        action_chunk_size: int = 1,
        allowed_episode_indices: set[int] | None = None,
        allowed_sources: set[str] | None = None,
        allowed_coarse_tasks: set[str] | None = None,
        task_contains: str | None = None,
        shared_tasks_only: bool = False,
        response_column: str = "response",
    ):
        self.root = Path(root)
        self.repo_id = repo_id or self._infer_repo_id()
        self.allowed_episode_indices = allowed_episode_indices
        self.allowed_sources = allowed_sources
        self.allowed_coarse_tasks = allowed_coarse_tasks
        self.task_contains = task_contains
        self.shared_tasks_only = shared_tasks_only
        self.response_column = response_column
        self.action_chunk_size = max(1, int(action_chunk_size))

        # 读取 meta
        with open(self.root / "meta" / "info.json") as f:
            self.info = json.load(f)

        # 读取 tasks
        self.tasks = {}
        with open(self.root / "meta" / "tasks.jsonl") as f:
            for line in f:
                t = json.loads(line)
                self.tasks[t["task_index"]] = t["task"]

        # 读取 episodes
        self.episodes = []
        with open(self.root / "meta" / "episodes.jsonl") as f:
            for line in f:
                self.episodes.append(json.loads(line))

        # 获取 video keys (图像特征名)
        self.video_keys = [
            k for k, v in self.info["features"].items()
            if v.get("dtype") == "video"
        ]
        self.episode_sources = self._load_episode_sources(episode_sources_path)
        self.manifest = self._load_manifest(manifest_path)
        self.shared_tasks = self._find_shared_tasks() if shared_tasks_only else None

        logger.info(
            f"Dataset: {self.root}, "
            f"episodes={len(self.episodes)}, "
            f"video_keys={self.video_keys}, "
            f"robot_type={self.info.get('robot_type', 'unknown')}, "
            f"repo_id={self.repo_id}"
        )

        # 构建全局 index → (episode_index, frame_index) 映射
        self._build_index()

    def _infer_repo_id(self) -> str:
        # /data/ph2d/duzetao/ph2d_20dim_v21_video -> duzetao/ph2d_20dim_v21_video
        return f"{self.root.parent.name}/{self.root.name}"

    def _load_manifest(self, manifest_path: str | None) -> dict[int, dict]:
        if manifest_path is None:
            return {}
        manifest = pd.read_csv(manifest_path)
        rows = {}
        for record in manifest.to_dict("records"):
            rows[int(record["episode_index"])] = record
        logger.info(f"Loaded PH2D manifest from {manifest_path}: {len(rows)} episodes")
        return rows

    def _load_episode_sources(self, episode_sources_path: str | None) -> dict[int, dict]:
        source_path = Path(episode_sources_path) if episode_sources_path else (
            self.root / "meta" / "ph2d_episode_sources.json"
        )
        if not source_path.is_file():
            logger.warning(f"No episode source metadata found at {source_path}; using source_label fallback")
            return {}

        with open(source_path) as f:
            data = json.load(f)

        episode_sources = {
            int(ep["episode_index"]): ep
            for ep in data.get("episodes", [])
        }
        source_counts: dict[str, int] = {}
        for ep in episode_sources.values():
            source = ep.get("source_type", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1
        logger.info(f"Loaded episode source metadata from {source_path}: {source_counts}")
        return episode_sources

    def _find_shared_tasks(self) -> set[str]:
        by_task: dict[str, set[str]] = {}
        for ep in self.episodes:
            ep_idx = int(ep["episode_index"])
            task = ep["tasks"][0] if ep.get("tasks") else self.tasks.get(0, "unknown")
            source = self.episode_sources.get(ep_idx, {}).get("source_type", "unknown")
            by_task.setdefault(task, set()).add(source)
        shared = {task for task, sources in by_task.items() if {"human", "robot"} <= sources}
        logger.info(f"Shared human/robot tasks: {len(shared)}")
        for task in sorted(shared):
            logger.info(f"  shared task: {task}")
        return shared

    def _build_index(self):
        """构建全局帧索引."""
        self.global_to_local = []  # [(episode_idx, frame_idx, task_str, source, embodiment, clean_task, coarse_task), ...]
        for ep in self.episodes:
            ep_idx = ep["episode_index"]
            length = ep["length"]
            task_str = ep["tasks"][0] if ep.get("tasks") else self.tasks.get(0, "unknown")
            source_meta = self.episode_sources.get(ep_idx, {})
            source = source_meta.get("source_type", "unknown")
            embodiment = source_meta.get("embodiment", "unknown")
            manifest_row = self.manifest.get(ep_idx, {})
            clean_task = manifest_row.get("clean_task", task_str)
            coarse_task = manifest_row.get("coarse_task", task_str)
            if self.allowed_episode_indices is not None and ep_idx not in self.allowed_episode_indices:
                continue
            if self.allowed_sources and source not in self.allowed_sources:
                continue
            if self.allowed_coarse_tasks and coarse_task not in self.allowed_coarse_tasks:
                continue
            if self.task_contains and self.task_contains.lower() not in task_str.lower():
                continue
            if self.shared_tasks is not None and task_str not in self.shared_tasks:
                continue
            max_start = length - self.action_chunk_size + 1
            if max_start <= 0:
                continue
            for frame_idx in range(max_start):
                self.global_to_local.append((ep_idx, frame_idx, task_str, source, embodiment, clean_task, coarse_task))

    def __len__(self):
        return len(self.global_to_local)

    def read_frame(self, episode_index: int, frame_index: int):
        """读取一帧的 state, action, images.

        Returns:
            dict with keys:
                - 'state': np.ndarray (state_dim,)
                - 'action': np.ndarray (action_dim,)
                - 'task': str
                - 'response': str
                - 'images': dict[video_key] -> np.ndarray (H, W, 3) uint8
        """
        chunk_idx = episode_index // self.info["chunks_size"]
        parquet_path = (
            self.root / "data" / f"chunk-{chunk_idx:03d}" /
            f"episode_{episode_index:06d}.parquet"
        )
        df = pd.read_parquet(parquet_path)
        row = df.iloc[frame_index]

        state = np.array(row["observation.state"], dtype=np.float32)
        if self.action_chunk_size > 1:
            action_rows = df.iloc[frame_index : frame_index + self.action_chunk_size]["action"].to_numpy()
            action = np.stack([np.array(a, dtype=np.float32) for a in action_rows], axis=0)
        else:
            action = np.array(row["action"], dtype=np.float32)
        task_index = int(row["task_index"])
        task = self.tasks.get(task_index, "unknown")
        response_column = getattr(self, "response_column", "response")
        response = _scalar_to_text(row[response_column]) if response_column in row.index else ""

        # 读取视频帧
        images = {}
        for vk in self.video_keys:
            video_path = (
                self.root / "videos" / f"chunk-{chunk_idx:03d}" /
                vk / f"episode_{episode_index:06d}.mp4"
            )
            img = self._decode_video_frame(str(video_path), frame_index)
            images[vk] = img

        return {
            "state": state,
            "action": action,
            "task": task,
            "response": response,
            "images": images,
        }

    @staticmethod
    def _decode_video_frame(video_path: str, frame_index: int) -> np.ndarray:
        """从 mp4 中解码指定帧. 返回 (H, W, 3) uint8 numpy array."""
        try:
            import torchvision.io as tvio
            # torchvision.io.read_video 返回 (T, H, W, C)
            # Fallback path. torchvision video decode is deprecated but still works
            # in the current environment.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                video, _, _ = tvio.read_video(
                    video_path,
                    start_pts=frame_index / 30.0,
                    end_pts=(frame_index + 1) / 30.0,
                    pts_unit="sec",
                )
            # 如果 pts 方式不好用, fallback 到读全部然后取帧
            if video.shape[0] == 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    video, _, _ = tvio.read_video(video_path)
                frame_index = min(frame_index, video.shape[0] - 1)
            return video[min(frame_index, video.shape[0] - 1)].numpy()
        except Exception:
            # Fallback: 用 cv2
            try:
                import cv2
                cap = cv2.VideoCapture(video_path)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ret, frame = cap.read()
                cap.release()
                if ret:
                    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            except ImportError:
                pass
            # 最后的 fallback: 返回全黑图
            logger.warning(f"Failed to decode frame {frame_index} from {video_path}")
            return np.zeros((224, 224, 3), dtype=np.uint8)


def sample_indices(total: int, num_samples: int) -> list[int]:
    """均匀采样 indices."""
    if num_samples >= total:
        return list(range(total))
    return np.linspace(0, total - 1, num_samples, dtype=int).tolist()


def sample_indices_balanced_by_source(reader: SimpleDatasetReader, num_samples: int) -> list[int]:
    """Uniformly sample frames inside each available source label."""
    groups: dict[str, list[int]] = {}
    for idx, (_, _, _, source, _, _, _) in enumerate(reader.global_to_local):
        groups.setdefault(source, []).append(idx)
    if len(groups) <= 1:
        return sample_indices(len(reader), num_samples)

    per_group = max(1, num_samples // len(groups))
    remainder = max(0, num_samples - per_group * len(groups))
    sampled: list[int] = []
    for group_idx, source in enumerate(sorted(groups)):
        target = per_group + (1 if group_idx < remainder else 0)
        local = groups[source]
        picked = np.linspace(0, len(local) - 1, min(target, len(local)), dtype=int).tolist()
        sampled.extend(local[i] for i in picked)
    return sorted(sampled)


def sample_indices_balanced(reader: SimpleDatasetReader, num_samples: int, balance_by: str | None) -> list[int]:
    """Uniformly sample frames inside label groups used for controlled H2R plots."""
    if balance_by in (None, "none"):
        return sample_indices(len(reader), num_samples)
    if balance_by == "source":
        return sample_indices_balanced_by_source(reader, num_samples)

    groups: dict[tuple, list[int]] = {}
    for idx, item in enumerate(reader.global_to_local):
        _, _, task, source, embodiment, _, coarse_task = item
        if balance_by == "coarse_task":
            key = (coarse_task,)
        elif balance_by == "coarse_task_source":
            key = (coarse_task, source)
        elif balance_by == "coarse_task_source_embodiment":
            key = (coarse_task, source, embodiment)
        elif balance_by == "task_source":
            key = (task, source)
        else:
            raise ValueError(f"Unknown balance_by: {balance_by}")
        groups.setdefault(key, []).append(idx)

    if len(groups) <= 1:
        return sample_indices(len(reader), num_samples)

    per_group = max(1, num_samples // len(groups))
    remainder = max(0, num_samples - per_group * len(groups))
    sampled: list[int] = []
    for group_idx, key in enumerate(sorted(groups)):
        target = per_group + (1 if group_idx < remainder else 0)
        local = groups[key]
        picked = np.linspace(0, len(local) - 1, min(target, len(local)), dtype=int).tolist()
        sampled.extend(local[i] for i in picked)
    return sorted(sampled)


# ──────────────────────────────────────────────────
# 2. 构造 Policy 需要的 batch dict
# ──────────────────────────────────────────────────

def resize_with_pad_chw(img: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Resize CHW image while preserving aspect ratio, then zero-pad to target size."""
    _, h, w = img.shape
    scale = min(target_h / h, target_w / w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = F.interpolate(
        img.unsqueeze(0),
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    out = torch.zeros((img.shape[0], target_h, target_w), dtype=resized.dtype)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    out[:, top:top + new_h, left:left + new_w] = resized
    return out


def _scalar_to_text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def prepare_batch(
    frames: list[dict],
    config: PI05Config,
    device: torch.device,
    data_feature_mapping: dict[str, str] | None = None,
    dtype=torch.bfloat16,
    override_prompt: str | None = None,
    prompt_from_response: bool = False,
    include_response: bool = False,
) -> dict:
    """把 SimpleDatasetReader 返回的 frame list 转成 policy.forward 需要的 batch dict.

    PI05Policy.prepare_images 期望 batch 中有 image_features 定义的 key, 如:
      "observation.images.base_0_rgb", "observation.images.left_wrist_0_rgb", ...
    每个 shape = (B, 3, H, W), 值在 [0, 1]

    PI05Policy.prepare_language 期望:
      "prompt": list[str]
      "state": (B, max_state_dim)
    """
    bsize = len(frames)

    # --- Images ---
    # 找出 config 中的 image feature keys
    img_feature_keys = [
        k for k, v in config.input_features.items()
        if v.type == FeatureType.VISUAL
    ]

    # 找出数据中可用的 video keys
    available_video_keys = list(frames[0]["images"].keys()) if frames[0]["images"] else []

    batch = {}
    for i, img_key in enumerate(img_feature_keys):
        if data_feature_mapping is not None:
            vk = data_feature_mapping.get(img_key)
        else:
            vk = available_video_keys[i] if i < len(available_video_keys) else None

        if vk is not None and vk in frames[0]["images"]:
            imgs = []
            for f in frames:
                img = f["images"][vk]  # (H, W, 3) uint8
                img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # (3, H, W) [0,1]
                expected_h, expected_w = config.input_features[img_key].shape[1:]
                img = resize_with_pad_chw(img, expected_h, expected_w)
                imgs.append(img)
            batch[img_key] = torch.stack(imgs).to(device=device, dtype=dtype)
        else:
            # 没有对应的视频 key, 填充 dummy
            shape = config.input_features[img_key].shape  # (3, H, W)
            batch[img_key] = torch.zeros(bsize, *shape, device=device, dtype=dtype)

    # --- State ---
    states = []
    for f in frames:
        s = torch.from_numpy(f["state"]).float()
        # Pad to max_state_dim
        if s.shape[0] < config.max_state_dim:
            s = F.pad(s, (0, config.max_state_dim - s.shape[0]))
        states.append(s)
    batch["state"] = torch.stack(states).to(device=device, dtype=dtype)

    # --- Action (不做 embedding 提取用, 但 normalize 可能需要) ---
    actions = []
    for f in frames:
        a = torch.from_numpy(f["action"]).float()
        if a.ndim == 1:
            if a.shape[0] < config.max_action_dim:
                a = F.pad(a, (0, config.max_action_dim - a.shape[0]))
        elif a.ndim == 2:
            if a.shape[-1] < config.max_action_dim:
                a = F.pad(a, (0, config.max_action_dim - a.shape[-1]))
        actions.append(a)
    batch["actions"] = torch.stack(actions).to(device=device, dtype=dtype)

    # --- Prompt ---
    if override_prompt is not None:
        batch["prompt"] = [override_prompt for _ in frames]
    elif prompt_from_response:
        batch["prompt"] = [f.get("response", "") for f in frames]
    else:
        batch["prompt"] = [f["task"] for f in frames]

    # --- Response ---
    if include_response:
        batch["response"] = [f.get("response", "") for f in frames]

    # --- img_is_pad ---
    num_cams = len(img_feature_keys)
    img_is_pad = torch.zeros(bsize, num_cams, dtype=torch.bool, device=device)
    for j, img_key in enumerate(img_feature_keys):
        if data_feature_mapping is not None:
            vk = data_feature_mapping.get(img_key)
        else:
            vk = available_video_keys[j] if j < len(available_video_keys) else None
        if vk is None or vk not in frames[0]["images"]:
            img_is_pad[:, j] = True
    batch["img_is_pad"] = img_is_pad

    return batch


# ──────────────────────────────────────────────────
# 3. 提取 VLM 最后一层 Embeddings
# ──────────────────────────────────────────────────

def masked_mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).float()
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


@torch.no_grad()
def extract_vlm_embeddings(
    policy: PI05Policy,
    batch: dict,
    pool_n_tokens: int = 200,
    pool_mode: str = "first200",
    include_response: bool = False,
    include_discrete_actions_in_prefix: bool = False,
):
    """提取 VLM backbone 最后一层的 mean-pooled embeddings.

    对应 h2r 论文中的做法: mean-pool the first `pool_n_tokens` output embeddings.

    数据流:
        batch → normalize_inputs → prepare_images, prepare_language
        → optionally prepare_response / prepare_discrete_actions
        → embed_prefix (SigLIP encode images + embed language/response/action tokens)
        → PaliGemmaWithExpert.forward(inputs_embeds=[prefix, None])
        → prefix_out (VLM last-layer hidden states)
        → mean-pool first pool_n_tokens tokens

    Args:
        policy: PI05Policy instance (已加载权重, eval mode)
        batch: dict, policy 需要的 batch 格式
        pool_n_tokens: mean-pool 的 token 数 (h2r 论文用 200)
        pool_mode:
          - first200: mean-pool first pool_n_tokens prefix tokens.
          - image0/image1: mean-pool tokens from one camera.
          - images: mean-pool all image tokens.
          - lang: mean-pool language prompt tokens only.
          - all_prefix: mean-pool every valid prefix token.
        include_response: Include batch["response"] tokens in the VLM prefix. Requires
            a PI05 checkpoint with config.predict_response=true.
        include_discrete_actions_in_prefix: Include FAST discrete action tokens in the
            VLM prefix, matching the training forward path.

    Returns:
        embeddings: (batch_size, 2048) float32 tensor on CPU
    """
    policy.eval()
    batch = normalize_batch_for_embedding(
        policy,
        batch,
        include_discrete_actions_in_prefix=include_discrete_actions_in_prefix,
    )

    images, img_masks = policy.prepare_images(batch)
    lang_tokens, lang_masks = policy.prepare_language(batch)
    response_tokens = None
    response_masks = None
    discrete_actions = None
    discrete_action_masks = None
    response_indicator_len = 0
    response_len = 0
    discrete_action_indicator_len = 0
    discrete_action_len = 0
    if include_response:
        if not policy.config.predict_response:
            raise ValueError("--include_response requires a checkpoint with policy.predict_response=true")
        if "response" not in batch:
            raise KeyError("batch must contain 'response' when include_response=True")
        response_tokens, response_masks = policy.prepare_response(batch)
        response_len = response_tokens.shape[1]
    if policy.config.predict_response:
        response_indicator_len = len(policy.language_tokenizer.encode("Response: ", add_special_tokens=False))
    if include_discrete_actions_in_prefix:
        if "discrete_actions" not in batch:
            batch = dict(batch)
            batch["discrete_actions"] = policy.normalize_discrete_actions(dict(batch))["actions"]
        discrete_actions, discrete_action_masks = policy.prepare_discrete_actions(batch)
        discrete_action_len = discrete_actions.shape[1]
        discrete_action_indicator_len = len(policy.language_tokenizer.encode("Action: ", add_special_tokens=False))

    # embed_prefix: SigLIP 编码图像 + embed language tokens → 拼接
    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        response_tokens=response_tokens,
        response_masks=response_masks,
        discrete_actions=discrete_actions,
        discrete_action_masks=discrete_action_masks,
    )
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    num_cross_att_tokens = prefix_embs.shape[1]

    # VLM backbone forward (只跑 PaliGemma, 不跑 action expert)
    # inputs_embeds=[prefix_embs, None] 表示只有 VLM 有输入, expert 为空
    (prefix_out, _), _ = policy.model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        n_cross_att_tokens=num_cross_att_tokens,
        use_cache=False,
        fill_kv_cache=True,
    )

    # prefix_out: (batch_size, seq_len, hidden_dim=2048)
    seq_len = prefix_out.shape[1]
    num_images = max(1, len(images))
    lang_len = lang_tokens.shape[1]
    state_indicator_len = 0
    state_len = 0
    state_end_indicator_len = 0
    if policy.config.state_type == "continuous":
        state_indicator_len = len(policy.language_tokenizer.encode("State: ", add_special_tokens=False))
        state_len = 1
        state_end_indicator_len = len(policy.language_tokenizer.encode(":\n", add_special_tokens=False))
    total_image_tokens = max(
        0,
        seq_len
        - lang_len
        - state_indicator_len
        - state_len
        - state_end_indicator_len
        - response_indicator_len
        - response_len
        - discrete_action_indicator_len
        - discrete_action_len,
    )
    image_tokens_per_view = total_image_tokens // num_images
    lang_start = min(total_image_tokens, seq_len)
    lang_end = min(lang_start + lang_len, seq_len)

    if pool_mode == "first200":
        start, end = 0, min(pool_n_tokens, seq_len)
    elif pool_mode == "image0":
        start, end = 0, min(image_tokens_per_view, seq_len)
    elif pool_mode == "image1":
        start = min(image_tokens_per_view, seq_len)
        end = min(2 * image_tokens_per_view, seq_len)
    elif pool_mode == "images":
        start, end = 0, min(total_image_tokens, seq_len)
    elif pool_mode == "lang":
        start, end = lang_start, lang_end
    elif pool_mode == "all_prefix":
        start, end = 0, seq_len
    else:
        raise ValueError(f"Unknown pool_mode: {pool_mode}")

    if end <= start:
        raise ValueError(
            f"pool_mode={pool_mode} selected an empty token span: "
            f"start={start}, end={end}, seq_len={seq_len}"
        )

    tokens = prefix_out[:, start:end, :]
    mask = prefix_pad_masks[:, start:end]
    pooled = masked_mean_pool(tokens, mask)
    return pooled.float().cpu()


# ──────────────────────────────────────────────────
# 4. 模型加载
# ──────────────────────────────────────────────────

def is_loadable_checkpoint_dir(path: Path) -> bool:
    return (
        (path / "config.json").is_file() and (path / "model.safetensors").is_file()
    ) or (
        (path / "train_config.json").is_file()
        and (path / "pytorch_model" / "mp_rank_00_model_states.pt").is_file()
    )


def checkpoint_step(path: Path) -> int:
    return int(path.name) if path.name.isdigit() else -1


def resolve_checkpoint_path(checkpoint_path: str) -> Path:
    path = Path(checkpoint_path)
    if is_loadable_checkpoint_dir(path):
        return path

    candidates = []
    if (path / "checkpoints").is_dir():
        candidates.extend(
            p for p in (path / "checkpoints").iterdir()
            if p.is_dir() and is_loadable_checkpoint_dir(p)
        )

    if not candidates and path.is_dir():
        for sibling in sorted(path.parent.glob("*_pi05")):
            if sibling == path or not (sibling / "checkpoints").is_dir():
                continue
            candidates.extend(
                p for p in (sibling / "checkpoints").iterdir()
                if p.is_dir() and is_loadable_checkpoint_dir(p)
            )

    if candidates:
        resolved = max(candidates, key=checkpoint_step)
        if resolved != path:
            logger.warning(f"Resolved checkpoint {checkpoint_path} -> {resolved}")
        return resolved

    raise FileNotFoundError(
        f"Could not find a loadable PI05 checkpoint under {checkpoint_path}. "
        "Expected either config.json + model.safetensors, or train_config.json + "
        "pytorch_model/mp_rank_00_model_states.pt."
    )


def parse_policy_feature(raw: dict) -> dict[str, PolicyFeature]:
    return {
        k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
        for k, v in raw.items()
    }


def make_pi05_config(raw_config: dict) -> PI05Config:
    allowed = {f.name for f in fields(PI05Config)}
    cfg_kwargs = {k: v for k, v in raw_config.items() if k in allowed}

    if "input_features" in raw_config:
        cfg_kwargs["input_features"] = parse_policy_feature(raw_config["input_features"])
    else:
        max_state_dim = int(cfg_kwargs.get("max_state_dim", 32))
        cfg_kwargs["input_features"] = {
            "state": PolicyFeature(type=FeatureType.STATE, shape=(max_state_dim,)),
            "camera0": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "camera1": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        }
    if "output_features" in raw_config:
        cfg_kwargs["output_features"] = parse_policy_feature(raw_config["output_features"])
    else:
        max_action_dim = int(cfg_kwargs.get("max_action_dim", 32))
        cfg_kwargs["output_features"] = {
            "actions": PolicyFeature(type=FeatureType.ACTION, shape=(max_action_dim,)),
        }
    if "normalization_mapping" in raw_config:
        cfg_kwargs["normalization_mapping"] = {
            k: NormalizationMode(v) for k, v in raw_config["normalization_mapping"].items()
        }
    if "num_steps" not in cfg_kwargs and "num_inference_steps" in raw_config:
        cfg_kwargs["num_steps"] = raw_config["num_inference_steps"]

    # Avoid recursively trying to load another pretrained policy during manual checkpoint load.
    if "pretrained_path" in allowed:
        cfg_kwargs["pretrained_path"] = None

    return PI05Config(**cfg_kwargs)


def remap_state_dict_for_policy(policy: PI05Policy, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    fixed_state_dict = policy._fix_pytorch_state_dict_keys(state_dict, policy.config)
    remapped = {}
    for key, value in fixed_state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if not key.startswith("model.") and not key.startswith("normalize_") and not key.startswith("unnormalize_"):
            key = f"model.{key}"
        remapped[key] = value
    return remapped


def load_checkpoint_state(checkpoint_path: str) -> tuple[Path, dict, dict[str, torch.Tensor]]:
    from safetensors.torch import load_file as load_safetensors

    checkpoint_dir = resolve_checkpoint_path(checkpoint_path)
    if (checkpoint_dir / "train_config.json").is_file():
        with open(checkpoint_dir / "train_config.json") as f:
            raw_config = json.load(f)["policy"]
        state_obj = torch.load(
            checkpoint_dir / "pytorch_model" / "mp_rank_00_model_states.pt",
            map_location="cpu",
            mmap=True,
        )
        state_dict = state_obj["module"]
    else:
        with open(checkpoint_dir / "config.json") as f:
            raw_config = json.load(f)
        state_dict = load_safetensors(str(checkpoint_dir / "model.safetensors"))
    return checkpoint_dir, raw_config, state_dict


def load_policy(
    checkpoint_path: str,
    device: torch.device,
    normalization_checkpoint_path: str | None = None,
) -> PI05Policy:
    """手动构造 PI05Config 并加载 checkpoint 权重.

    支持两类 checkpoint:
      1. 普通 save_pretrained: config.json + model.safetensors
      2. DeepSpeed/Accelerate: train_config.json + pytorch_model/mp_rank_00_model_states.pt
    """
    checkpoint_dir, raw_config, state_dict = load_checkpoint_state(checkpoint_path)
    config = make_pi05_config(raw_config)
    logger.info(f"Loaded model state from {checkpoint_dir}")

    policy = PI05Policy(config)

    state_dict = remap_state_dict_for_policy(policy, state_dict)
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(f"Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    if normalization_checkpoint_path is not None:
        norm_dir, _, norm_state_dict = load_checkpoint_state(normalization_checkpoint_path)
        norm_state_dict = remap_state_dict_for_policy(policy, norm_state_dict)
        current = policy.state_dict()
        updates = {
            k: v
            for k, v in norm_state_dict.items()
            if (k.startswith("normalize_") or k.startswith("unnormalize_")) and k in current
        }
        if updates:
            current.update(updates)
            policy.load_state_dict(current, strict=False)
            logger.info(f"Loaded {len(updates)} normalization buffers from {norm_dir}")
        else:
            logger.warning(f"No normalization buffers found in {norm_dir}")

    policy.to(device=device, dtype=torch.bfloat16)
    policy.eval()
    return policy


def apply_policy_embedding_overrides(
    policy: PI05Policy,
    *,
    force_predict_response: bool = False,
    constant_image_inputs: bool = False,
    zero_state_inputs: bool = False,
) -> None:
    if force_predict_response:
        policy.config.predict_response = True
    if constant_image_inputs:
        policy.config.constant_image_inputs = True
    if zero_state_inputs:
        policy.config.zero_state_inputs = True


def normalize_batch_for_embedding(
    policy: PI05Policy,
    batch: dict,
    *,
    include_discrete_actions_in_prefix: bool = False,
) -> dict:
    if include_discrete_actions_in_prefix:
        batch = _apply_action_representation(policy.config, batch)
    if getattr(policy.config, "zero_state_inputs", False) and "state" in batch:
        batch_without_state = dict(batch)
        state = batch_without_state.pop("state")
        normalized = policy.normalize_inputs(batch_without_state)
        normalized["state"] = torch.zeros_like(state)
        return normalized

    batch = policy.normalize_inputs(batch)
    return _apply_pi05_input_ablations(policy.config, batch)


# ──────────────────────────────────────────────────
# 5. t-SNE 可视化
# ──────────────────────────────────────────────────

def plot_tsne(embeddings, labels, label_name, output_path, perplexity=30):
    """对 embeddings 做 t-SNE 并保存图片."""
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logger.info(f"t-SNE: {embeddings.shape[0]} samples, dim={embeddings.shape[1]}")
    if embeddings.shape[0] < 2:
        logger.warning(f"Skipping t-SNE for {label_name}: need at least 2 samples")
        return
    perp = min(perplexity, max(1, embeddings.shape[0] - 1))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
    coords = tsne.fit_transform(embeddings)

    unique_labels = sorted(set(labels))
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    colors = [label_to_idx[l] for l in labels]

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.scatter(coords[:, 0], coords[:, 1], c=colors, cmap="tab10", alpha=0.7, s=20)

    if len(unique_labels) <= 20:
        handles = []
        for i, label in enumerate(unique_labels):
            c = plt.cm.tab10(i / max(len(unique_labels) - 1, 1))
            h = ax.scatter([], [], c=[c], label=label[:60], s=40)
            handles.append(h)
        ax.legend(handles=handles, loc="best", fontsize=7, ncol=1)

    ax.set_title(f"t-SNE of VLM Last-Layer Embeddings (colored by {label_name})")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def plot_tsne_multi_source(all_embeddings, all_sources, output_path, perplexity=30):
    """多数据源 t-SNE, 按 source (human/robot) 用不同 marker 区分."""
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    embeddings = np.concatenate(all_embeddings, axis=0)
    sources = sum(all_sources, [])
    if embeddings.shape[0] < 2:
        logger.warning("Skipping multi-source t-SNE: need at least 2 samples")
        return

    perp = min(perplexity, max(1, embeddings.shape[0] - 1))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    unique_sources = sorted(set(sources))
    markers = {"human": "o", "robot": "^"}
    marker_list = ["o", "^", "s", "D", "v", "<", ">"]
    colors = plt.cm.tab10.colors

    for i, src in enumerate(unique_sources):
        mask = np.array([s == src for s in sources])
        marker = markers.get(src, marker_list[i % len(marker_list)])
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   marker=marker, alpha=0.7, s=30, label=src, color=colors[i % len(colors)])

    ax.legend(loc="best", fontsize=11)
    ax.set_title("t-SNE: Human vs Robot VLM Embeddings")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {output_path}")


def save_embedding_diagnostics(
    embeddings: np.ndarray,
    output_dir: str,
    sources: list[str],
    embodiments: list[str],
    tasks: list[str],
    coarse_tasks: list[str],
    responses: list[str] | None = None,
) -> None:
    """Save lightweight numeric diagnostics next to the t-SNE plots."""
    from collections import Counter

    lines = [
        f"embeddings: {tuple(embeddings.shape)}",
        f"source counts: {dict(Counter(map(str, sources)))}",
        f"embodiment counts: {dict(Counter(map(str, embodiments)))}",
        f"coarse task counts: {dict(Counter(map(str, coarse_tasks)))}",
        f"task unique: {len(set(tasks))}",
    ]
    if responses is not None:
        nonempty_responses = [str(item) for item in responses if str(item)]
        lines.append(f"response unique nonempty: {len(set(nonempty_responses))}")
        if nonempty_responses:
            lines.append(f"response counts: {dict(Counter(nonempty_responses))}")

    try:
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import silhouette_score
        from sklearn.model_selection import StratifiedKFold, cross_val_score

        n_components = min(50, embeddings.shape[0] - 1, embeddings.shape[1])
        if n_components >= 1:
            pca = PCA(n_components=n_components, random_state=42)
            x = pca.fit_transform(embeddings)
            lines.append(f"PCA{n_components} explained variance: {pca.explained_variance_ratio_.sum():.4f}")

            source_set = sorted(set(sources))
            if len(source_set) >= 2:
                lines.append(f"source silhouette PCA{n_components}: {silhouette_score(x, sources):.4f}")
                source_counts = Counter(sources)
                n_splits = min(5, min(source_counts.values()))
                if n_splits >= 2:
                    clf = LogisticRegression(max_iter=2000)
                    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                    scores = cross_val_score(clf, x, sources, cv=cv)
                    lines.append(
                        f"source linear probe PCA{n_components} CV acc: "
                        f"{scores.mean():.4f} +/- {scores.std():.4f}"
                    )

            coarse_set = sorted(set(coarse_tasks))
            if len(coarse_set) >= 2:
                lines.append(f"coarse task silhouette PCA{n_components}: {silhouette_score(x, coarse_tasks):.4f}")
    except Exception as exc:
        lines.append(f"diagnostics_error: {type(exc).__name__}: {exc}")

    out_path = Path(output_dir) / "embedding_diagnostics.txt"
    out_path.write_text("\n".join(lines) + "\n")
    logger.info(f"Saved diagnostics: {out_path}")


def load_split_episode_indices(split_file: str | None, split_name: str | None) -> set[int] | None:
    if split_file is None or split_name is None:
        return None
    with open(split_file) as f:
        splits = json.load(f)
    if split_name not in splits:
        raise KeyError(f"Split '{split_name}' not found in {split_file}. Available: {sorted(splits)}")
    return {int(ep) for ep in splits[split_name]}


# ──────────────────────────────────────────────────
# 6. Main
# ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract VLM embeddings and run t-SNE (h2r Figure 5 reproduction)"
    )
    parser.add_argument("--checkpoint", type=str, default="/data/pi05_base",
                        help="PI05 checkpoint directory (contains config.json + model.safetensors)")
    parser.add_argument("--normalization_checkpoint", type=str, default=None,
                        help="Optional checkpoint to copy normalization buffers from")
    parser.add_argument("--dataset_root", type=str, nargs="+",
                        default=["/data/ph2d/duzetao/ph2d_20dim_v21_video"],
                        help="Path(s) to LeRobot v2.1 dataset root(s)")
    parser.add_argument("--source_label", type=str, nargs="+",
                        default=["human"],
                        help="Fallback label for each dataset when episode source metadata is unavailable")
    parser.add_argument("--repo_id", type=str, default=None,
                        help="Dataset repo_id used for OpenTau feature mapping; inferred from root if omitted")
    parser.add_argument("--episode_sources", type=str, default=None,
                        help="Path to ph2d_episode_sources.json; defaults to dataset_root/meta/ph2d_episode_sources.json")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Path to PH2D manifest CSV generated by claude/ph2d/build_h2r_artifacts.py")
    parser.add_argument("--split_file", type=str, default=None,
                        help="Path to PH2D split JSON generated by claude/ph2d/build_h2r_artifacts.py")
    parser.add_argument("--split_name", type=str, default=None,
                        help="Split key inside --split_file, e.g. test_shared or train_shared")
    parser.add_argument("--filter_source", type=str, nargs="*", default=None,
                        help="Optional source_type filter, e.g. --filter_source human robot")
    parser.add_argument("--filter_coarse_task", type=str, nargs="*", default=None,
                        help="Optional coarse task filter from the PH2D manifest")
    parser.add_argument("--filter_task_contains", type=str, default=None,
                        help="Only sample tasks whose text contains this substring")
    parser.add_argument("--shared_tasks_only", action="store_true",
                        help="Only sample tasks that have both human and robot episodes")
    parser.add_argument("--balanced_source", action="store_true",
                        help="Sample approximately the same number of frames from each source_type")
    parser.add_argument("--balance_by", type=str, default=None,
                        choices=[
                            "none",
                            "source",
                            "coarse_task",
                            "coarse_task_source",
                            "coarse_task_source_embodiment",
                            "task_source",
                        ],
                        help="Controlled sampling group. Overrides --balanced_source when set.")
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of samples per dataset")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--pool_n_tokens", type=int, default=200,
                        help="Number of prefix tokens to mean-pool")
    parser.add_argument("--pool_mode", type=str, default="first200",
                        choices=["first200", "image0", "image1", "images", "lang", "all_prefix"],
                        help="Which VLM output token span to mean-pool")
    parser.add_argument("--override_prompt", type=str, default=None,
                        help="Use this prompt for every sampled frame instead of the dataset task text")
    parser.add_argument("--prompt_from_response", action="store_true",
                        help="Use each frame's response text as its prompt; useful for canonical-prompt response runs")
    parser.add_argument("--include_response", action="store_true",
                        help="Read response from parquet and include response tokens in the VLM prefix")
    parser.add_argument("--include_discrete_actions_in_prefix", action="store_true",
                        help="Include FAST discrete action tokens in the VLM prefix")
    parser.add_argument("--response_column", type=str, default="response",
                        help="Parquet string column to expose as frame['response']")
    parser.add_argument("--force_predict_response", action="store_true",
                        help="Force policy.config.predict_response=true for embedding extraction")
    parser.add_argument("--constant_image_inputs", action="store_true",
                        help="Replace extracted images with a neutral constant image during embedding extraction")
    parser.add_argument("--zero_state_inputs", action="store_true",
                        help="Replace normalized state with zeros during embedding extraction")
    parser.add_argument("--output_dir", type=str, default="outputs/tsne_analysis")
    parser.add_argument("--perplexity", type=float, default=30)
    args = parser.parse_args()

    assert len(args.dataset_root) == len(args.source_label), \
        "dataset_root 和 source_label 数量必须一致"

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # 加载模型
    policy = load_policy(args.checkpoint, device, normalization_checkpoint_path=args.normalization_checkpoint)
    apply_policy_embedding_overrides(
        policy,
        force_predict_response=args.force_predict_response,
        constant_image_inputs=args.constant_image_inputs,
        zero_state_inputs=args.zero_state_inputs,
    )

    all_embeddings = []
    all_tasks = []
    all_clean_tasks = []
    all_coarse_tasks = []
    all_sources = []
    all_embodiments = []
    all_responses = []
    all_episode_indices = []
    all_frame_indices = []
    allowed_episode_indices = load_split_episode_indices(args.split_file, args.split_name)
    if allowed_episode_indices is not None:
        logger.info(f"Using split {args.split_name}: {len(allowed_episode_indices)} episodes")

    for ds_root, ds_source in zip(args.dataset_root, args.source_label):
        logger.info(f"=== Processing: {ds_root} (source={ds_source}) ===")

        reader = SimpleDatasetReader(
            ds_root,
            repo_id=args.repo_id,
            episode_sources_path=args.episode_sources,
            manifest_path=args.manifest,
            action_chunk_size=policy.config.chunk_size if args.include_discrete_actions_in_prefix else 1,
            allowed_episode_indices=allowed_episode_indices,
            allowed_sources=set(args.filter_source) if args.filter_source else None,
            allowed_coarse_tasks=set(args.filter_coarse_task) if args.filter_coarse_task else None,
            task_contains=args.filter_task_contains,
            shared_tasks_only=args.shared_tasks_only,
            response_column=args.response_column,
        )
        if len(reader) == 0:
            logger.warning(f"No frames selected for {ds_root}; skipping")
            continue
        balance_by = args.balance_by
        if balance_by is None and args.balanced_source:
            balance_by = "source"
        indices = sample_indices_balanced(reader, args.num_samples, balance_by)
        data_feature_mapping = DATA_FEATURES_NAME_MAPPING.get(reader.repo_id)
        if data_feature_mapping is None:
            logger.warning(f"No DATA_FEATURES_NAME_MAPPING for {reader.repo_id}; falling back to video order")

        ds_embeddings = []
        ds_tasks = []
        ds_clean_tasks = []
        ds_coarse_tasks = []
        ds_sources = []
        ds_embodiments = []
        ds_responses = []
        ds_episode_indices = []
        ds_frame_indices = []

        for i in range(0, len(indices), args.batch_size):
            batch_indices = indices[i:i + args.batch_size]
            frames = []
            for idx in batch_indices:
                ep_idx, frame_idx, task_str, source, embodiment, clean_task, coarse_task = reader.global_to_local[idx]
                frame = reader.read_frame(ep_idx, frame_idx)
                frames.append(frame)
                ds_tasks.append(task_str)
                ds_clean_tasks.append(clean_task)
                ds_coarse_tasks.append(coarse_task)
                ds_sources.append(source if source != "unknown" else ds_source)
                ds_embodiments.append(embodiment)
                ds_responses.append(frame.get("response", ""))
                ds_episode_indices.append(ep_idx)
                ds_frame_indices.append(frame_idx)

            batch = prepare_batch(
                frames,
                policy.config,
                device,
                data_feature_mapping=data_feature_mapping,
                override_prompt=args.override_prompt,
                prompt_from_response=args.prompt_from_response,
                include_response=args.include_response,
            )
            emb = extract_vlm_embeddings(
                policy,
                batch,
                pool_n_tokens=args.pool_n_tokens,
                pool_mode=args.pool_mode,
                include_response=args.include_response,
                include_discrete_actions_in_prefix=args.include_discrete_actions_in_prefix,
            )
            ds_embeddings.append(emb)

            processed = min(i + len(batch_indices), len(indices))
            if (i // args.batch_size) % 10 == 0:
                logger.info(f"  {processed}/{len(indices)} samples")

        ds_embeddings = torch.cat(ds_embeddings, dim=0).numpy()
        all_embeddings.append(ds_embeddings)
        all_tasks.append(ds_tasks)
        all_clean_tasks.append(ds_clean_tasks)
        all_coarse_tasks.append(ds_coarse_tasks)
        all_sources.append(ds_sources)
        all_embodiments.append(ds_embodiments)
        all_responses.append(ds_responses)
        all_episode_indices.append(ds_episode_indices)
        all_frame_indices.append(ds_frame_indices)

        # 单数据集 t-SNE (按 task 着色)
        plot_tsne(
            ds_embeddings, ds_tasks, "task",
            os.path.join(args.output_dir, f"tsne_{ds_source}_by_task.png"),
            perplexity=args.perplexity,
        )
        if len(set(ds_coarse_tasks)) > 1:
            plot_tsne(
                ds_embeddings, ds_coarse_tasks, "coarse_task",
                os.path.join(args.output_dir, f"tsne_{ds_source}_by_coarse_task.png"),
                perplexity=args.perplexity,
            )

    # 保存 raw embeddings
    np.savez(
        os.path.join(args.output_dir, "embeddings.npz"),
        **{f"embeddings_{i}": e for i, e in enumerate(all_embeddings)},
        **{f"tasks_{i}": np.array(t) for i, t in enumerate(all_tasks)},
        **{f"clean_tasks_{i}": np.array(t) for i, t in enumerate(all_clean_tasks)},
        **{f"coarse_tasks_{i}": np.array(t) for i, t in enumerate(all_coarse_tasks)},
        **{f"sources_{i}": np.array(s) for i, s in enumerate(all_sources)},
        **{f"embodiments_{i}": np.array(s) for i, s in enumerate(all_embodiments)},
        **{f"responses_{i}": np.array(s) for i, s in enumerate(all_responses)},
        **{f"episode_indices_{i}": np.array(s) for i, s in enumerate(all_episode_indices)},
        **{f"frame_indices_{i}": np.array(s) for i, s in enumerate(all_frame_indices)},
        pool_mode=np.array(args.pool_mode),
        split_name=np.array(args.split_name or ""),
        balance_by=np.array(balance_by or "none"),
        override_prompt=np.array(args.override_prompt or ""),
        prompt_from_response=np.array(bool(args.prompt_from_response)),
        include_response=np.array(bool(args.include_response)),
        include_discrete_actions_in_prefix=np.array(bool(args.include_discrete_actions_in_prefix)),
        response_column=np.array(args.response_column),
        force_predict_response=np.array(bool(args.force_predict_response)),
        constant_image_inputs=np.array(bool(args.constant_image_inputs)),
        zero_state_inputs=np.array(bool(args.zero_state_inputs)),
    )
    logger.info(f"Raw embeddings saved to {args.output_dir}/embeddings.npz")

    # 合并 t-SNE (按 source 着色)
    combined_emb = np.concatenate(all_embeddings, axis=0)
    combined_sources = sum(all_sources, [])
    combined_embodiments = sum(all_embodiments, [])
    combined_responses = sum(all_responses, [])
    combined_tasks = sum(all_tasks, [])
    combined_coarse_tasks = sum(all_coarse_tasks, [])
    plot_tsne(
        combined_emb, combined_sources, "source",
        os.path.join(args.output_dir, "tsne_by_source.png"),
        perplexity=args.perplexity,
    )
    if any(e != "unknown" for e in combined_embodiments):
        plot_tsne(
            combined_emb, combined_embodiments, "embodiment",
            os.path.join(args.output_dir, "tsne_by_embodiment.png"),
            perplexity=args.perplexity,
        )
    if len(set(combined_coarse_tasks)) > 1:
        plot_tsne(
            combined_emb, combined_coarse_tasks, "coarse_task",
            os.path.join(args.output_dir, "tsne_by_coarse_task.png"),
            perplexity=args.perplexity,
        )
    save_embedding_diagnostics(
        combined_emb,
        args.output_dir,
        combined_sources,
        combined_embodiments,
        combined_tasks,
        combined_coarse_tasks,
        combined_responses,
    )

    # 多数据源对比 t-SNE
    if len(all_embeddings) > 1:
        plot_tsne_multi_source(
            all_embeddings, all_sources,
            os.path.join(args.output_dir, "tsne_human_vs_robot.png"),
            perplexity=args.perplexity,
        )

    logger.info("All done!")


if __name__ == "__main__":
    main()
