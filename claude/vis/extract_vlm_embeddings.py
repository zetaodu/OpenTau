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
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Add OpenTau src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from opentau.configs.types import FeatureType, PolicyFeature
from opentau.policies.pi05.configuration_pi05 import PI05Config
from opentau.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks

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

    def __init__(self, root: str):
        self.root = Path(root)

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
        logger.info(
            f"Dataset: {self.root}, "
            f"episodes={len(self.episodes)}, "
            f"video_keys={self.video_keys}, "
            f"robot_type={self.info.get('robot_type', 'unknown')}"
        )

        # 构建全局 index → (episode_index, frame_index) 映射
        self._build_index()

    def _build_index(self):
        """构建全局帧索引."""
        self.global_to_local = []  # [(episode_idx, frame_idx, task_str), ...]
        for ep in self.episodes:
            ep_idx = ep["episode_index"]
            length = ep["length"]
            task_str = ep["tasks"][0] if ep.get("tasks") else self.tasks.get(0, "unknown")
            for frame_idx in range(length):
                self.global_to_local.append((ep_idx, frame_idx, task_str))

    def __len__(self):
        return len(self.global_to_local)

    def read_frame(self, episode_index: int, frame_index: int):
        """读取一帧的 state, action, images.

        Returns:
            dict with keys:
                - 'state': np.ndarray (state_dim,)
                - 'action': np.ndarray (action_dim,)
                - 'task': str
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
        action = np.array(row["action"], dtype=np.float32)
        task_index = int(row["task_index"])
        task = self.tasks.get(task_index, "unknown")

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
            "images": images,
        }

    @staticmethod
    def _decode_video_frame(video_path: str, frame_index: int) -> np.ndarray:
        """从 mp4 中解码指定帧. 返回 (H, W, 3) uint8 numpy array."""
        try:
            import torchvision.io as tvio
            # torchvision.io.read_video 返回 (T, H, W, C)
            # 为了效率只读少量帧
            video, _, _ = tvio.read_video(
                video_path,
                start_pts=frame_index,
                end_pts=frame_index + 1,
                pts_unit="sec",
            )
            # 如果 pts 方式不好用, fallback 到读全部然后取帧
            if video.shape[0] == 0:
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


# ──────────────────────────────────────────────────
# 2. 构造 Policy 需要的 batch dict
# ──────────────────────────────────────────────────

def prepare_batch(
    frames: list[dict],
    config: PI05Config,
    device: torch.device,
    dtype=torch.bfloat16,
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
        if i < len(available_video_keys):
            vk = available_video_keys[i]
            imgs = []
            for f in frames:
                img = f["images"][vk]  # (H, W, 3) uint8
                img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # (3, H, W) [0,1]
                # Resize to expected shape
                expected_h, expected_w = config.input_features[img_key].shape[1:]
                img = F.interpolate(
                    img.unsqueeze(0), size=(expected_h, expected_w),
                    mode="bilinear", align_corners=False
                ).squeeze(0)
                imgs.append(img)
            batch[img_key] = torch.stack(imgs).to(device=device, dtype=dtype)
        else:
            # 没有对应的视频 key, 填充 dummy (全灰)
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
        if a.shape[0] < config.max_action_dim:
            a = F.pad(a, (0, config.max_action_dim - a.shape[0]))
        actions.append(a)
    batch["actions"] = torch.stack(actions).to(device=device, dtype=dtype)

    # --- Prompt ---
    batch["prompt"] = [f["task"] for f in frames]

    # --- img_is_pad ---
    num_cams = len(img_feature_keys)
    img_is_pad = torch.zeros(bsize, num_cams, dtype=torch.bool, device=device)
    # 超出 available_video_keys 数量的 camera 标记为 pad
    for j in range(len(available_video_keys), num_cams):
        img_is_pad[:, j] = True
    batch["img_is_pad"] = img_is_pad

    return batch


# ──────────────────────────────────────────────────
# 3. 提取 VLM 最后一层 Embeddings
# ──────────────────────────────────────────────────

@torch.no_grad()
def extract_vlm_embeddings(policy: PI05Policy, batch: dict, pool_n_tokens: int = 200):
    """提取 VLM backbone 最后一层的 mean-pooled embeddings.

    对应 h2r 论文中的做法: mean-pool the first `pool_n_tokens` output embeddings.

    数据流:
        batch → normalize_inputs → prepare_images, prepare_language
        → embed_prefix (SigLIP encode images + embed language tokens)
        → PaliGemmaWithExpert.forward(inputs_embeds=[prefix, None])
        → prefix_out (VLM last-layer hidden states)
        → mean-pool first pool_n_tokens tokens

    Args:
        policy: PI05Policy instance (已加载权重, eval mode)
        batch: dict, policy 需要的 batch 格式
        pool_n_tokens: mean-pool 的 token 数 (h2r 论文用 200)

    Returns:
        embeddings: (batch_size, 2048) float32 tensor on CPU
    """
    policy.eval()
    batch = policy.normalize_inputs(batch)

    images, img_masks = policy.prepare_images(batch)
    lang_tokens, lang_masks = policy.prepare_language(batch)

    # embed_prefix: SigLIP 编码图像 + embed language tokens → 拼接
    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks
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
    # 取前 pool_n_tokens 个 token, masked mean pooling
    n_tokens = min(pool_n_tokens, prefix_out.shape[1])
    tokens = prefix_out[:, :n_tokens, :]  # (B, n_tokens, D)
    mask = prefix_pad_masks[:, :n_tokens].unsqueeze(-1).float()  # (B, n_tokens, 1)

    pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, D)
    return pooled.float().cpu()


# ──────────────────────────────────────────────────
# 4. 模型加载
# ──────────────────────────────────────────────────

def load_policy(checkpoint_path: str, device: torch.device) -> PI05Policy:
    """手动构造 PI05Config 并加载 checkpoint 权重.

    绕过 draccus 解析问题 (checkpoint config.json 包含旧字段).
    """
    from safetensors.torch import load_file as load_safetensors

    with open(os.path.join(checkpoint_path, "config.json")) as f:
        ckpt_cfg = json.load(f)

    config = PI05Config(
        n_obs_steps=ckpt_cfg.get("n_obs_steps", 1),
        chunk_size=ckpt_cfg.get("chunk_size", 50),
        n_action_steps=ckpt_cfg.get("n_action_steps", 50),
        max_state_dim=ckpt_cfg.get("max_state_dim", 32),
        max_action_dim=ckpt_cfg.get("max_action_dim", 32),
        predict_response=ckpt_cfg.get("predict_response", False),
        num_steps=ckpt_cfg.get("num_inference_steps", ckpt_cfg.get("num_steps", 10)),
        input_features={
            k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
            for k, v in ckpt_cfg.get("input_features", {}).items()
        },
        output_features={
            k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
            for k, v in ckpt_cfg.get("output_features", {}).items()
        },
        pretrained_path=None,
        init_strategy="no_init",
    )

    policy = PI05Policy(config)

    # 加载权重
    weights_path = os.path.join(checkpoint_path, "model.safetensors")
    state_dict = load_safetensors(weights_path)
    state_dict = policy._fix_pytorch_state_dict_keys(state_dict, policy.config)
    missing, unexpected = policy.model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(f"Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    policy.to(device=device, dtype=torch.bfloat16)
    policy.eval()
    return policy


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
    perp = min(perplexity, max(5, embeddings.shape[0] - 1))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, n_iter=1000)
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

    perp = min(perplexity, max(5, embeddings.shape[0] - 1))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42, n_iter=1000)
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


# ──────────────────────────────────────────────────
# 6. Main
# ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract VLM embeddings and run t-SNE (h2r Figure 5 reproduction)"
    )
    parser.add_argument("--checkpoint", type=str, default="/data/pi05_base",
                        help="PI05 checkpoint directory (contains config.json + model.safetensors)")
    parser.add_argument("--dataset_root", type=str, nargs="+",
                        default=["/data/ph2d/duzetao/ph2d_20dim_v21_video"],
                        help="Path(s) to LeRobot v2.1 dataset root(s)")
    parser.add_argument("--source_label", type=str, nargs="+",
                        default=["human"],
                        help="Label for each dataset (e.g., human robot)")
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of samples per dataset")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--pool_n_tokens", type=int, default=200,
                        help="Number of prefix tokens to mean-pool")
    parser.add_argument("--output_dir", type=str, default="outputs/tsne_analysis")
    parser.add_argument("--perplexity", type=float, default=30)
    args = parser.parse_args()

    assert len(args.dataset_root) == len(args.source_label), \
        "dataset_root 和 source_label 数量必须一致"

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # 加载模型
    policy = load_policy(args.checkpoint, device)

    all_embeddings = []
    all_tasks = []
    all_sources = []

    for ds_root, ds_source in zip(args.dataset_root, args.source_label):
        logger.info(f"=== Processing: {ds_root} (source={ds_source}) ===")

        reader = SimpleDatasetReader(ds_root)
        indices = sample_indices(len(reader), args.num_samples)

        ds_embeddings = []
        ds_tasks = []

        for i in range(0, len(indices), args.batch_size):
            batch_indices = indices[i:i + args.batch_size]
            frames = []
            for idx in batch_indices:
                ep_idx, frame_idx, task_str = reader.global_to_local[idx]
                frame = reader.read_frame(ep_idx, frame_idx)
                frames.append(frame)
                ds_tasks.append(task_str)

            batch = prepare_batch(frames, policy.config, device)
            emb = extract_vlm_embeddings(policy, batch, pool_n_tokens=args.pool_n_tokens)
            ds_embeddings.append(emb)

            processed = min(i + len(batch_indices), len(indices))
            if (i // args.batch_size) % 10 == 0:
                logger.info(f"  {processed}/{len(indices)} samples")

        ds_embeddings = torch.cat(ds_embeddings, dim=0).numpy()
        all_embeddings.append(ds_embeddings)
        all_tasks.append(ds_tasks)
        all_sources.append([ds_source] * len(ds_tasks))

        # 单数据集 t-SNE (按 task 着色)
        plot_tsne(
            ds_embeddings, ds_tasks, "task",
            os.path.join(args.output_dir, f"tsne_{ds_source}_by_task.png"),
            perplexity=args.perplexity,
        )

    # 保存 raw embeddings
    np.savez(
        os.path.join(args.output_dir, "embeddings.npz"),
        **{f"embeddings_{i}": e for i, e in enumerate(all_embeddings)},
        **{f"tasks_{i}": np.array(t) for i, t in enumerate(all_tasks)},
        **{f"sources_{i}": np.array(s) for i, s in enumerate(all_sources)},
    )
    logger.info(f"Raw embeddings saved to {args.output_dir}/embeddings.npz")

    # 合并 t-SNE (按 source 着色)
    combined_emb = np.concatenate(all_embeddings, axis=0)
    combined_sources = sum(all_sources, [])
    plot_tsne(
        combined_emb, combined_sources, "source",
        os.path.join(args.output_dir, "tsne_by_source.png"),
        perplexity=args.perplexity,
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
