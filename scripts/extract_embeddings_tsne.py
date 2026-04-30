"""Extract VLM last-layer embeddings from PI05 model and visualize with t-SNE.

Reproduces the t-SNE analysis from the h2r paper (Figure 5):
- Pass human/robot data through the VLM backbone
- Mean-pool the first N output tokens (prefix = image + language)
- Visualize with t-SNE, coloring by embodiment type or task

Usage:
    python scripts/extract_embeddings_tsne.py \
        --checkpoint /data/pi05_base \
        --dataset_root /data/ph2d/duzetao/ph2d_20dim_v21_video \
        --dataset_repo_id duzetao/ph2d_20dim_v21_video \
        --num_samples 200 \
        --output_dir outputs/tsne_analysis
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

# Add OpenTau to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from opentau.datasets.lerobot_dataset import LeRobotDataset
from opentau.policies.pi05.configuration_pi05 import PI05Config
from opentau.policies.pi05.modeling_pi05 import PI05Policy


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def make_att_2d_masks(pad_masks, att_masks, n_cross_att_tokens=None, cross_att_pad_masks=None):
    """Reproduce the attention mask construction from modeling_pi05."""
    from opentau.policies.pi05.modeling_pi05 import make_att_2d_masks as _make_att_2d_masks
    return _make_att_2d_masks(pad_masks, att_masks, n_cross_att_tokens, cross_att_pad_masks)


@torch.no_grad()
def extract_vlm_embeddings(policy, batch, pool_n_tokens=200):
    """Extract mean-pooled VLM last-layer embeddings from a batch.

    Following h2r paper: mean-pool the first `pool_n_tokens` output embeddings
    from the VLM backbone's final layer.

    Args:
        policy: PI05Policy instance
        batch: dict with keys matching policy input format
        pool_n_tokens: number of prefix tokens to mean-pool (default 200, as in h2r)

    Returns:
        embeddings: (batch_size, hidden_dim) tensor
    """
    policy.eval()
    batch = policy.normalize_inputs(batch)

    images, img_masks = policy.prepare_images(batch)
    lang_tokens, lang_masks = policy.prepare_language(batch)

    # Get prefix embeddings (image + language tokens)
    prefix_embs, prefix_pad_masks, prefix_att_masks = policy.model.embed_prefix(
        images, img_masks, lang_tokens, lang_masks
    )
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

    num_cross_att_tokens = prefix_embs.shape[1]

    # Forward through VLM backbone (PaliGemma) only — no action expert
    (prefix_out, _), _ = policy.model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        n_cross_att_tokens=num_cross_att_tokens,
        use_cache=False,
        fill_kv_cache=True,
    )

    # prefix_out: (batch_size, seq_len, hidden_dim)
    # Mean-pool the first pool_n_tokens tokens (with padding mask)
    n_tokens = min(pool_n_tokens, prefix_out.shape[1])
    tokens = prefix_out[:, :n_tokens, :]  # (B, n_tokens, D)
    mask = prefix_pad_masks[:, :n_tokens].unsqueeze(-1).float()  # (B, n_tokens, 1)

    # Masked mean pooling
    pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    return pooled.float().cpu()


def load_dataset(dataset_root, repo_id, num_samples=200):
    """Load a LeRobotDataset and return a subset of samples."""
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=dataset_root,
    )
    logger.info(f"Dataset loaded: {len(dataset)} samples, repo_id={repo_id}")

    # Sample indices evenly across the dataset
    total = len(dataset)
    if num_samples >= total:
        indices = list(range(total))
    else:
        indices = np.linspace(0, total - 1, num_samples, dtype=int).tolist()

    return dataset, indices


def collate_batch(samples, device, dtype=torch.bfloat16):
    """Collate a list of dataset samples into a batch dict."""
    batch = {}
    keys = samples[0].keys()

    for key in keys:
        vals = [s[key] for s in samples]
        if isinstance(vals[0], torch.Tensor):
            batch[key] = torch.stack(vals).to(device=device, dtype=dtype)
        elif isinstance(vals[0], str):
            batch[key] = vals
        elif isinstance(vals[0], (int, float)):
            batch[key] = torch.tensor(vals, device=device)
        else:
            batch[key] = vals

    return batch


def run_extraction(policy, dataset, indices, device, batch_size=4, pool_n_tokens=200):
    """Extract embeddings for all specified indices."""
    all_embeddings = []
    all_tasks = []

    for i in range(0, len(indices), batch_size):
        batch_indices = indices[i:i + batch_size]
        samples = [dataset[idx] for idx in batch_indices]

        # Collect task labels
        for s in samples:
            task = s.get("prompt", s.get("task", "unknown"))
            if isinstance(task, list):
                task = task[0]
            all_tasks.append(str(task))

        batch = collate_batch(samples, device)
        embeddings = extract_vlm_embeddings(policy, batch, pool_n_tokens=pool_n_tokens)
        all_embeddings.append(embeddings)

        if (i // batch_size) % 10 == 0:
            logger.info(f"Processed {i + len(batch_indices)}/{len(indices)} samples")

    all_embeddings = torch.cat(all_embeddings, dim=0).numpy()
    return all_embeddings, all_tasks


def plot_tsne(embeddings, labels, label_name, output_path, perplexity=30):
    """Run t-SNE and save visualization."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logger.info(f"Running t-SNE on {embeddings.shape[0]} samples, dim={embeddings.shape[1]}")
    tsne = TSNE(n_components=2, perplexity=min(perplexity, embeddings.shape[0] - 1),
                random_state=42, n_iter=1000)
    coords = tsne.fit_transform(embeddings)

    # Assign colors by label
    unique_labels = sorted(set(labels))
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    colors = [label_to_idx[l] for l in labels]

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=colors, cmap="tab10",
                         alpha=0.7, s=20)

    # Legend
    if len(unique_labels) <= 20:
        handles = []
        for i, label in enumerate(unique_labels):
            h = ax.scatter([], [], c=[plt.cm.tab10(i / max(len(unique_labels) - 1, 1))],
                           label=label[:60], s=40)
            handles.append(h)
        ax.legend(handles=handles, loc="best", fontsize=7, ncol=1)

    ax.set_title(f"t-SNE of VLM Last-Layer Embeddings (colored by {label_name})")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved t-SNE plot to {output_path}")


def plot_tsne_multi_source(all_embeddings, all_labels, all_sources, output_path, perplexity=30):
    """t-SNE with source (human/robot) as shape and task as color."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = sum(all_labels, [])
    sources = sum(all_sources, [])

    logger.info(f"Running t-SNE on {embeddings.shape[0]} samples from {len(set(sources))} sources")
    tsne = TSNE(n_components=2, perplexity=min(perplexity, embeddings.shape[0] - 1),
                random_state=42, n_iter=1000)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(1, 1, figsize=(12, 9))

    unique_sources = sorted(set(sources))
    markers = {"human": "o", "robot": "^"}
    # Fallback markers
    marker_list = ["o", "^", "s", "D", "v", "<", ">"]

    for i, src in enumerate(unique_sources):
        mask = np.array([s == src for s in sources])
        marker = markers.get(src, marker_list[i % len(marker_list)])
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   marker=marker, alpha=0.7, s=30, label=src)

    ax.legend(loc="best", fontsize=9)
    ax.set_title("t-SNE of VLM Embeddings by Data Source")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved multi-source t-SNE plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract VLM embeddings and run t-SNE")
    parser.add_argument("--checkpoint", type=str, default="/data/pi05_base",
                        help="Path to pretrained PI05 checkpoint")
    parser.add_argument("--dataset_root", type=str, nargs="+",
                        default=["/data/ph2d/duzetao/ph2d_20dim_v21_video"],
                        help="Path(s) to dataset root(s)")
    parser.add_argument("--dataset_repo_id", type=str, nargs="+",
                        default=["duzetao/ph2d_20dim_v21_video"],
                        help="Dataset repo ID(s)")
    parser.add_argument("--source_label", type=str, nargs="+",
                        default=["human"],
                        help="Label for each dataset source (e.g., human robot)")
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of samples per dataset")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--pool_n_tokens", type=int, default=200,
                        help="Number of prefix tokens to mean-pool (h2r uses 200)")
    parser.add_argument("--output_dir", type=str, default="outputs/tsne_analysis")
    parser.add_argument("--perplexity", type=float, default=30)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model - manually construct config to avoid draccus parsing issues
    # with legacy checkpoint config fields
    logger.info(f"Loading model from {args.checkpoint}")
    import json
    from safetensors.torch import load_file as load_safetensors
    from opentau.configs.types import FeatureType, PolicyFeature

    with open(os.path.join(args.checkpoint, "config.json")) as f:
        ckpt_cfg = json.load(f)

    # Build PI05Config with only the fields it accepts
    config = PI05Config(
        n_obs_steps=ckpt_cfg.get("n_obs_steps", 1),
        chunk_size=ckpt_cfg.get("chunk_size", 50),
        n_action_steps=ckpt_cfg.get("n_action_steps", 50),
        max_state_dim=ckpt_cfg.get("max_state_dim", 32),
        max_action_dim=ckpt_cfg.get("max_action_dim", 32),
        predict_response=ckpt_cfg.get("predict_response", False),
        num_steps=ckpt_cfg.get("num_inference_steps", 10),
        input_features={
            k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
            for k, v in ckpt_cfg.get("input_features", {}).items()
        },
        output_features={
            k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
            for k, v in ckpt_cfg.get("output_features", {}).items()
        },
        pretrained_path=None,  # we load weights manually
        init_strategy="no_init",
    )

    policy = PI05Policy(config)

    # Load weights
    weights_path = os.path.join(args.checkpoint, "model.safetensors")
    state_dict = load_safetensors(weights_path)
    # Use the policy's key remapping
    state_dict = policy._fix_pytorch_state_dict_keys(state_dict, policy.config)
    missing, unexpected = policy.model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(f"Missing keys: {missing[:5]}... ({len(missing)} total)")
    if unexpected:
        logger.warning(f"Unexpected keys: {unexpected[:5]}... ({len(unexpected)} total)")

    policy.to(device=device, dtype=torch.bfloat16)
    policy.eval()
    logger.info("Model loaded")

    all_embeddings = []
    all_tasks = []
    all_sources = []

    for ds_root, ds_repo, ds_source in zip(
        args.dataset_root, args.dataset_repo_id, args.source_label, strict=False
    ):
        logger.info(f"Processing dataset: {ds_repo} (source={ds_source})")
        dataset, indices = load_dataset(ds_root, ds_repo, args.num_samples)
        embeddings, tasks = run_extraction(
            policy, dataset, indices, device,
            batch_size=args.batch_size,
            pool_n_tokens=args.pool_n_tokens,
        )
        all_embeddings.append(embeddings)
        all_tasks.append(tasks)
        all_sources.append([ds_source] * len(tasks))

        # Per-dataset t-SNE colored by task
        plot_tsne(
            embeddings, tasks, "task",
            os.path.join(args.output_dir, f"tsne_{ds_source}_by_task.png"),
            perplexity=args.perplexity,
        )

    # Save raw embeddings for later analysis
    np.savez(
        os.path.join(args.output_dir, "embeddings.npz"),
        **{f"embeddings_{i}": e for i, e in enumerate(all_embeddings)},
        **{f"tasks_{i}": t for i, t in enumerate(all_tasks)},
        **{f"sources_{i}": s for i, s in enumerate(all_sources)},
    )
    logger.info(f"Saved raw embeddings to {args.output_dir}/embeddings.npz")

    # Multi-source t-SNE (when multiple datasets provided)
    if len(all_embeddings) > 1:
        plot_tsne_multi_source(
            all_embeddings, all_tasks, all_sources,
            os.path.join(args.output_dir, "tsne_multi_source.png"),
            perplexity=args.perplexity,
        )

    # Combined t-SNE colored by source
    combined_emb = np.concatenate(all_embeddings, axis=0)
    combined_sources = sum(all_sources, [])
    plot_tsne(
        combined_emb, combined_sources, "source",
        os.path.join(args.output_dir, "tsne_by_source.png"),
        perplexity=args.perplexity,
    )

    logger.info("Done!")


if __name__ == "__main__":
    main()
