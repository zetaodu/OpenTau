#!/usr/bin/env python3
"""Extract dense per-episode PI05 VLM embeddings and plot PH2D trajectories."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from claude.vis.extract_vlm_embeddings import (  # noqa: E402
    SimpleDatasetReader,
    extract_vlm_embeddings,
    load_policy,
    load_split_episode_indices,
    prepare_batch,
)
from opentau.datasets.standard_data_format_mapping import DATA_FEATURES_NAME_MAPPING  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeTrajectory:
    episode_index: int
    source: str
    embodiment: str
    task: str
    clean_task: str
    coarse_task: str
    length: int


def _source_sort_key(source: str) -> tuple[int, str]:
    preferred = {"human": 0, "robot": 1}
    return preferred.get(source, 10), source


def select_episode_trajectories(
    reader: SimpleDatasetReader,
    max_episodes_per_source: int,
    min_frames: int,
    episode_ids: set[int] | None = None,
) -> list[EpisodeTrajectory]:
    """Select long enough episodes, balanced by source."""
    episodes: dict[int, dict] = {}
    for ep_idx, frame_idx, task, source, embodiment, clean_task, coarse_task in reader.global_to_local:
        ep_idx = int(ep_idx)
        if episode_ids is not None and ep_idx not in episode_ids:
            continue
        row = episodes.setdefault(
            ep_idx,
            {
                "episode_index": ep_idx,
                "source": str(source),
                "embodiment": str(embodiment),
                "task": str(task),
                "clean_task": str(clean_task),
                "coarse_task": str(coarse_task),
                "max_frame": -1,
                "count": 0,
            },
        )
        row["max_frame"] = max(int(row["max_frame"]), int(frame_idx))
        row["count"] += 1

    by_source: dict[str, list[EpisodeTrajectory]] = {}
    for row in episodes.values():
        length = int(row["max_frame"]) + 1
        if length < min_frames or int(row["count"]) < min_frames:
            continue
        traj = EpisodeTrajectory(
            episode_index=int(row["episode_index"]),
            source=str(row["source"]),
            embodiment=str(row["embodiment"]),
            task=str(row["task"]),
            clean_task=str(row["clean_task"]),
            coarse_task=str(row["coarse_task"]),
            length=length,
        )
        by_source.setdefault(traj.source, []).append(traj)

    selected: list[EpisodeTrajectory] = []
    for source in sorted(by_source, key=_source_sort_key):
        candidates = sorted(by_source[source], key=lambda item: (-item.length, item.episode_index))
        selected.extend(candidates[:max_episodes_per_source])
    return selected


def uniform_frame_indices(length: int, frames_per_episode: int) -> list[int]:
    """Uniformly sample unique frame indices, including start and end."""
    if length <= 0:
        return []
    count = min(int(frames_per_episode), int(length))
    if count <= 1:
        return [0]
    return np.unique(np.rint(np.linspace(0, length - 1, count)).astype(int)).tolist()


def project_embeddings(
    embeddings: np.ndarray,
    method: str,
    perplexity: float,
    random_state: int,
) -> np.ndarray:
    if embeddings.shape[0] < 2:
        raise ValueError("Need at least two embeddings for projection")
    if method == "pca":
        return PCA(n_components=2, random_state=random_state).fit_transform(embeddings)
    if method == "tsne":
        x = embeddings
        if x.shape[1] > 50:
            x = PCA(n_components=min(50, x.shape[0] - 1), random_state=random_state).fit_transform(x)
        safe_perplexity = min(float(perplexity), max(1.0, (x.shape[0] - 1) / 3))
        return TSNE(
            n_components=2,
            perplexity=safe_perplexity,
            random_state=random_state,
            init="pca",
            learning_rate="auto",
            max_iter=1000,
        ).fit_transform(x)
    raise ValueError(f"Unknown projection method: {method}")


def _source_color(source: str) -> str:
    return {"human": "tab:blue", "robot": "tab:orange"}.get(source, "tab:gray")


def plot_trajectories(
    coords: np.ndarray,
    episode_indices: np.ndarray,
    frame_indices: np.ndarray,
    sources: np.ndarray,
    output_path: Path,
    title: str,
    color_by: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    unique_episodes = sorted(set(episode_indices.tolist()))

    if color_by == "time":
        all_progress = np.zeros(len(coords), dtype=np.float32)
        for ep_idx in unique_episodes:
            mask = episode_indices == ep_idx
            frames = frame_indices[mask].astype(np.float32)
            denom = max(float(frames.max() - frames.min()), 1.0)
            all_progress[mask] = (frames - frames.min()) / denom

    used_sources: set[str] = set()
    for ep_idx in unique_episodes:
        mask = episode_indices == ep_idx
        order = np.argsort(frame_indices[mask])
        indices = np.flatnonzero(mask)[order]
        xy = coords[indices]
        source = str(sources[indices[0]])
        color = _source_color(source)

        if color_by == "source":
            label = source if source not in used_sources else None
            used_sources.add(source)
            ax.plot(xy[:, 0], xy[:, 1], "-o", color=color, linewidth=1.4, markersize=3.5, alpha=0.82, label=label)
            ax.scatter(xy[0, 0], xy[0, 1], marker="s", s=70, color=color, edgecolor="black", linewidth=0.8)
            ax.scatter(xy[-1, 0], xy[-1, 1], marker="X", s=80, color=color, edgecolor="black", linewidth=0.8)
        else:
            ax.plot(xy[:, 0], xy[:, 1], "-", color=color, linewidth=1.0, alpha=0.35)

        ax.text(xy[-1, 0], xy[-1, 1], f" ep{ep_idx}", fontsize=7)

    if color_by == "time":
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=all_progress, cmap="viridis", s=22, edgecolor="none")
        fig.colorbar(scatter, ax=ax, label="normalized episode time")
    else:
        ax.legend(loc="best")

    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_summary(
    output_dir: Path,
    trajectories: list[EpisodeTrajectory],
    frames_per_episode: int,
    embeddings: np.ndarray,
    methods: list[str],
) -> None:
    with (output_dir / "trajectory_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode_index", "source", "embodiment", "coarse_task", "length", "sampled_frames", "task"])
        for traj in trajectories:
            writer.writerow(
                [
                    traj.episode_index,
                    traj.source,
                    traj.embodiment,
                    traj.coarse_task,
                    traj.length,
                    len(uniform_frame_indices(traj.length, frames_per_episode)),
                    traj.clean_task or traj.task,
                ]
            )

    source_counts: dict[str, int] = {}
    for traj in trajectories:
        source_counts[traj.source] = source_counts.get(traj.source, 0) + 1
    lines = [
        f"selected_episodes: {len(trajectories)}",
        f"source_episode_counts: {source_counts}",
        f"frames_per_episode_target: {frames_per_episode}",
        f"embeddings: {tuple(embeddings.shape)}",
        f"projection_methods: {', '.join(methods)}",
        "start marker: square",
        "end marker: X",
    ]
    (output_dir / "trajectory_diagnostics.txt").write_text("\n".join(lines) + "\n")


def parse_episode_ids(raw: str | None) -> set[int] | None:
    if not raw:
        return None
    return {int(item.strip()) for item in raw.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--normalization_checkpoint", default=None)
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--repo_id", default=None)
    parser.add_argument("--episode_sources", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--split_file", default=None)
    parser.add_argument("--split_name", default=None)
    parser.add_argument("--filter_source", nargs="*", default=None)
    parser.add_argument("--filter_coarse_task", nargs="*", default=None)
    parser.add_argument("--filter_task_contains", default=None)
    parser.add_argument("--episode_ids", default=None, help="Comma-separated explicit episode indices")
    parser.add_argument("--max_episodes_per_source", type=int, default=4)
    parser.add_argument("--frames_per_episode", type=int, default=40)
    parser.add_argument("--min_frames", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--pool_n_tokens", type=int, default=200)
    parser.add_argument(
        "--pool_mode",
        choices=["first200", "image0", "image1", "images", "lang", "all_prefix"],
        default="first200",
    )
    parser.add_argument("--method", choices=["pca", "tsne", "both"], default="both")
    parser.add_argument("--perplexity", type=float, default=30)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split_episode_ids = load_split_episode_indices(args.split_file, args.split_name)
    explicit_episode_ids = parse_episode_ids(args.episode_ids)
    if split_episode_ids is not None and explicit_episode_ids is not None:
        allowed_episode_indices = split_episode_ids & explicit_episode_ids
    else:
        allowed_episode_indices = explicit_episode_ids or split_episode_ids

    reader = SimpleDatasetReader(
        args.dataset_root,
        repo_id=args.repo_id,
        episode_sources_path=args.episode_sources,
        manifest_path=args.manifest,
        allowed_episode_indices=allowed_episode_indices,
        allowed_sources=set(args.filter_source) if args.filter_source else None,
        allowed_coarse_tasks=set(args.filter_coarse_task) if args.filter_coarse_task else None,
        task_contains=args.filter_task_contains,
    )
    trajectories = select_episode_trajectories(
        reader,
        max_episodes_per_source=args.max_episodes_per_source,
        min_frames=args.min_frames,
        episode_ids=explicit_episode_ids,
    )
    if not trajectories:
        raise ValueError("No trajectories selected. Check split/filter/min_frames settings.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = load_policy(args.checkpoint, device, normalization_checkpoint_path=args.normalization_checkpoint)
    data_feature_mapping = DATA_FEATURES_NAME_MAPPING.get(reader.repo_id)
    if data_feature_mapping is None:
        logger.warning(f"No DATA_FEATURES_NAME_MAPPING for {reader.repo_id}; falling back to video order")

    all_embeddings = []
    all_episode_indices = []
    all_frame_indices = []
    all_sources = []
    all_embodiments = []
    all_tasks = []
    all_coarse_tasks = []

    for traj in trajectories:
        frame_ids = uniform_frame_indices(traj.length, args.frames_per_episode)
        logger.info(
            "Extracting episode=%s source=%s frames=%s length=%s",
            traj.episode_index,
            traj.source,
            len(frame_ids),
            traj.length,
        )
        for start in range(0, len(frame_ids), args.batch_size):
            batch_frame_ids = frame_ids[start:start + args.batch_size]
            frames = [reader.read_frame(traj.episode_index, frame_idx) for frame_idx in batch_frame_ids]
            batch = prepare_batch(frames, policy.config, device, data_feature_mapping=data_feature_mapping)
            emb = extract_vlm_embeddings(
                policy,
                batch,
                pool_n_tokens=args.pool_n_tokens,
                pool_mode=args.pool_mode,
            )
            all_embeddings.append(emb.numpy())
            all_episode_indices.extend([traj.episode_index] * len(batch_frame_ids))
            all_frame_indices.extend(batch_frame_ids)
            all_sources.extend([traj.source] * len(batch_frame_ids))
            all_embodiments.extend([traj.embodiment] * len(batch_frame_ids))
            all_tasks.extend([traj.clean_task or traj.task] * len(batch_frame_ids))
            all_coarse_tasks.extend([traj.coarse_task] * len(batch_frame_ids))

    embeddings = np.concatenate(all_embeddings, axis=0).astype(np.float32)
    episode_indices = np.asarray(all_episode_indices, dtype=np.int64)
    frame_indices = np.asarray(all_frame_indices, dtype=np.int64)
    sources = np.asarray(all_sources)
    embodiments = np.asarray(all_embodiments)
    tasks = np.asarray(all_tasks)
    coarse_tasks = np.asarray(all_coarse_tasks)

    np.savez(
        output_dir / "dense_trajectory_embeddings.npz",
        embeddings=embeddings,
        episode_indices=episode_indices,
        frame_indices=frame_indices,
        sources=sources,
        embodiments=embodiments,
        tasks=tasks,
        coarse_tasks=coarse_tasks,
        pool_mode=np.asarray(args.pool_mode),
    )

    methods = ["pca", "tsne"] if args.method == "both" else [args.method]
    for method in methods:
        coords = project_embeddings(embeddings, method, args.perplexity, args.random_state)
        np.save(output_dir / f"coords_{method}.npy", coords)
        title = f"Dense PH2D PI05 trajectory embeddings ({method.upper()}, {args.pool_mode})"
        plot_trajectories(
            coords,
            episode_indices,
            frame_indices,
            sources,
            output_dir / f"dense_trajectory_{method}_by_source.png",
            title,
            color_by="source",
        )
        plot_trajectories(
            coords,
            episode_indices,
            frame_indices,
            sources,
            output_dir / f"dense_trajectory_{method}_by_time.png",
            title,
            color_by="time",
        )

    save_summary(output_dir, trajectories, args.frames_per_episode, embeddings, methods)
    logger.info("Saved dense trajectory outputs to %s", output_dir)


if __name__ == "__main__":
    main()
