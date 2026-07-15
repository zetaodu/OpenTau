#!/usr/bin/env python3
"""Visualize PH2D action chunks exactly in the PI05 training representation.

This diagnostic answers one question: are human and robot action targets already
separable before the VLM gets involved?

It reads an OpenTau training config, samples action chunks from the configured
human/robot datasets, converts actions with the same chunk-relative delta
representation used by PI05, normalizes with the same training-episode stats,
and writes PCA/t-SNE plots plus simple separability metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from opentau.datasets.compute_stats import aggregate_stats
from opentau.datasets.utils import cast_stats_to_numpy, load_episodes_stats, load_tasks


LOGGER = logging.getLogger("visualize_training_action_chunks")


@dataclass(frozen=True)
class EpisodeInfo:
    dataset_index: int
    source: str
    episode_index: int
    length: int
    task: str
    response: str
    parquet_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_path",
        type=Path,
        default=Path("/data/OpenTau/configs/ph2d/train_ph2d_shared_h2r_50_50_global_response_ee_delta_pi05.json"),
    )
    parser.add_argument("--output_dir", type=Path, default=Path("/data/ph2d_viz/training_action_chunks_ee_delta_10k"))
    parser.add_argument("--num_chunks", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sampling_mode",
        choices=["random_frame", "phase_aligned"],
        default="random_frame",
        help=(
            "random_frame matches the previous diagnostic: sample episodes and frame indices independently "
            "within each source. phase_aligned samples paired human/robot chunks from the same response "
            "and approximately the same normalized episode phase."
        ),
    )
    parser.add_argument("--tsne_samples", type=int, default=3_000)
    parser.add_argument("--perplexity", type=float, default=40.0)
    parser.add_argument("--pca_dims", type=int, default=50)
    parser.add_argument(
        "--xyz_only",
        action="store_true",
        help="Only visualize xyz dims from each configured pose slice, e.g. [0:3] and [10:13].",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parquet_path(root: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunks_size = int(info["chunks_size"])
    chunk_index = episode_index // chunks_size
    return root / info["data_path"].format(chunk_index=chunk_index, episode_index=episode_index)


def load_episode_infos(cfg: dict[str, Any]) -> tuple[list[EpisodeInfo], dict[str, Any]]:
    datasets = cfg["dataset_mixture"]["datasets"]
    all_infos: list[EpisodeInfo] = []
    roots: dict[str, Path] = {}

    for dataset_index, ds in enumerate(datasets):
        root = Path(ds["root"])
        roots[str(root)] = root
        info = load_json(root / "meta" / "info.json")
        episodes_meta = {int(row["episode_index"]): row for row in read_jsonl(root / "meta" / "episodes.jsonl")}
        tasks_raw, _ = load_tasks(root)
        tasks = {int(k): v for k, v in tasks_raw.items()}
        source = "human" if dataset_index == 0 else "robot"

        for episode_index in ds["episodes"]:
            episode_index = int(episode_index)
            meta = episodes_meta[episode_index]
            task = meta.get("tasks", [""])[0]
            path = parquet_path(root, info, episode_index)
            if not path.is_file():
                raise FileNotFoundError(path)

            # Response is frame-level in this dataset. Read only the first row here;
            # the full parquet is loaded later during chunk sampling.
            df_head = pd.read_parquet(path, columns=["response", "task_index"])
            response = str(df_head["response"].iloc[0]) if "response" in df_head else ""
            if not task and "task_index" in df_head:
                task = tasks.get(int(df_head["task_index"].iloc[0]), "")

            all_infos.append(
                EpisodeInfo(
                    dataset_index=dataset_index,
                    source=source,
                    episode_index=episode_index,
                    length=int(meta["length"]),
                    task=task,
                    response=response,
                    parquet_path=path,
                )
            )

    return all_infos, cfg


def aggregate_action_stats_for_config(cfg: dict[str, Any], action_key: str) -> dict[str, np.ndarray]:
    stats_by_dataset: list[dict[str, dict[str, np.ndarray]]] = []
    for ds in cfg["dataset_mixture"]["datasets"]:
        root = Path(ds["root"])
        all_ep_stats = load_episodes_stats(root)
        selected = [all_ep_stats[int(ep)] for ep in ds["episodes"]]
        stats_by_dataset.append(aggregate_stats(selected))

    merged = aggregate_stats(stats_by_dataset)
    if action_key not in merged:
        raise KeyError(f"Action key {action_key!r} not found in aggregated stats keys {sorted(merged)}")
    return merged[action_key]


def rotation_6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    a1 = rot6d[..., :3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-2)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def apply_ee_delta(actions: np.ndarray, state: np.ndarray, pose_slices: list[list[int]]) -> np.ndarray:
    converted = actions.copy()
    for start, end in pose_slices:
        state_xyz = state[start : start + 3]
        state_rot6d = state[start + 3 : end]
        action_xyz = actions[:, start : start + 3]
        action_rot6d = actions[:, start + 3 : end]

        state_rot = rotation_6d_to_matrix(state_rot6d)
        action_rot = rotation_6d_to_matrix(action_rot6d)
        converted[:, start : start + 3] = action_xyz - state_xyz[None, :]
        delta_rot = state_rot[None, :, :].transpose(0, 2, 1) @ action_rot
        converted[:, start + 3 : end] = matrix_to_rotation_6d(delta_rot)
    return converted


def apply_action_representation(
    actions: np.ndarray,
    state: np.ndarray,
    *,
    action_representation: str,
    pose_slices: list[list[int]],
) -> np.ndarray:
    if action_representation == "absolute":
        return actions.copy()
    if action_representation == "ee_delta":
        return apply_ee_delta(actions, state, pose_slices)
    if action_representation == "delta":
        return actions - state[None, : actions.shape[-1]]
    raise ValueError(f"Unsupported action_representation: {action_representation}")


def normalize_mean_std(actions: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    return (actions - mean[None, :]) / (std[None, :] + 1e-8)


def pad_chunk(actions: np.ndarray, chunk_size: int) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(chunk_size, dtype=bool)
    if actions.shape[0] >= chunk_size:
        return actions[:chunk_size], mask
    padded = np.repeat(actions[-1:], chunk_size, axis=0)
    padded[: actions.shape[0]] = actions
    mask[actions.shape[0] :] = True
    return padded, mask


def frame_from_phase(length: int, phase: float) -> int:
    if length <= 1:
        return 0
    return int(np.clip(round(phase * (length - 1)), 0, length - 1))


def sample_episode_chunks_random_frame(
    episode_infos: list[EpisodeInfo],
    *,
    num_chunks: int,
    rng: np.random.Generator,
) -> list[tuple[EpisodeInfo, int]]:
    by_source: dict[str, list[EpisodeInfo]] = {"human": [], "robot": []}
    for info in episode_infos:
        by_source[info.source].append(info)

    chunks: list[tuple[EpisodeInfo, int]] = []
    per_source = {"human": num_chunks // 2, "robot": num_chunks - num_chunks // 2}
    for source, count in per_source.items():
        episodes = by_source[source]
        if not episodes:
            raise ValueError(f"No episodes for source {source}")
        episode_ids = rng.integers(0, len(episodes), size=count)
        for episode_id in episode_ids:
            ep_info = episodes[int(episode_id)]
            frame_idx = int(rng.integers(0, max(ep_info.length, 1)))
            chunks.append((ep_info, frame_idx))
    rng.shuffle(chunks)
    return chunks


def sample_episode_chunks_phase_aligned(
    episode_infos: list[EpisodeInfo],
    *,
    num_chunks: int,
    rng: np.random.Generator,
) -> list[tuple[EpisodeInfo, int]]:
    """Sample paired human/robot chunks at matching task response and phase."""
    by_response_source: dict[str, dict[str, list[EpisodeInfo]]] = {}
    for info in episode_infos:
        response = info.response or info.task
        by_response_source.setdefault(response, {"human": [], "robot": []})[info.source].append(info)

    valid_responses = [
        response
        for response, by_source in by_response_source.items()
        if by_source["human"] and by_source["robot"]
    ]
    if not valid_responses:
        raise ValueError("No response has both human and robot episodes; cannot phase-align.")

    # Each pair contributes one human and one robot chunk.
    pair_count = num_chunks // 2
    chunks: list[tuple[EpisodeInfo, int]] = []
    for _ in range(pair_count):
        response = str(rng.choice(valid_responses))
        phase = float(rng.random())
        human_ep = rng.choice(by_response_source[response]["human"])
        robot_ep = rng.choice(by_response_source[response]["robot"])
        chunks.append((human_ep, frame_from_phase(human_ep.length, phase)))
        chunks.append((robot_ep, frame_from_phase(robot_ep.length, phase)))

    if len(chunks) < num_chunks:
        response = str(rng.choice(valid_responses))
        phase = float(rng.random())
        human_ep = rng.choice(by_response_source[response]["human"])
        chunks.append((human_ep, frame_from_phase(human_ep.length, phase)))

    rng.shuffle(chunks)
    return chunks


def build_action_arrays(
    cfg: dict[str, Any],
    episode_infos: list[EpisodeInfo],
    *,
    num_chunks: int,
    seed: int,
    sampling_mode: str,
) -> tuple[dict[str, np.ndarray], dict[str, list[Any]]]:
    policy = cfg["policy"]
    datasets = cfg["dataset_mixture"]["datasets"]
    mapping = datasets[0]["data_features_name_mapping"]
    state_key = mapping["state"]
    action_key = mapping["actions"]
    chunk_size = int(policy["chunk_size"])
    max_action_dim = int(policy.get("max_action_dim", 32))
    pose_slices = [[int(a), int(b)] for a, b in policy.get("action_delta_pose_slices", [])]
    action_representation = policy.get("action_representation", "absolute")
    action_stats = aggregate_action_stats_for_config(cfg, action_key)

    rng = np.random.default_rng(seed)
    if sampling_mode == "random_frame":
        sampled = sample_episode_chunks_random_frame(episode_infos, num_chunks=num_chunks, rng=rng)
    elif sampling_mode == "phase_aligned":
        sampled = sample_episode_chunks_phase_aligned(episode_infos, num_chunks=num_chunks, rng=rng)
    else:
        raise ValueError(f"Unsupported sampling_mode: {sampling_mode}")
    df_cache: dict[Path, pd.DataFrame] = {}

    absolute_chunks: list[np.ndarray] = []
    delta_chunks: list[np.ndarray] = []
    normalized_delta_chunks: list[np.ndarray] = []
    action_pad_fraction: list[float] = []
    metadata: dict[str, list[Any]] = {
        "source": [],
        "dataset_index": [],
        "episode_index": [],
        "frame_index": [],
        "length": [],
        "task": [],
        "response": [],
        "chunk_pad_fraction": [],
        "phase": [],
    }

    for n, (ep_info, frame_idx) in enumerate(sampled, start=1):
        if ep_info.parquet_path not in df_cache:
            df_cache[ep_info.parquet_path] = pd.read_parquet(
                ep_info.parquet_path, columns=[state_key, action_key, "frame_index", "response"]
            )
        df = df_cache[ep_info.parquet_path]

        state = np.asarray(df[state_key].iloc[frame_idx], dtype=np.float32)
        end = min(frame_idx + chunk_size, len(df))
        actions = np.stack([np.asarray(x, dtype=np.float32) for x in df[action_key].iloc[frame_idx:end]], axis=0)
        actions, pad_mask = pad_chunk(actions, chunk_size)

        delta_actions = apply_action_representation(
            actions,
            state,
            action_representation=action_representation,
            pose_slices=pose_slices,
        )
        normalized_delta_actions = normalize_mean_std(delta_actions, action_stats)

        # Match OpenTau vector padding to max_action_dim.
        def pad_dim(x: np.ndarray) -> np.ndarray:
            out = np.zeros((x.shape[0], max_action_dim), dtype=np.float32)
            out[:, : x.shape[1]] = x
            return out

        absolute_chunks.append(pad_dim(actions))
        delta_chunks.append(pad_dim(delta_actions))
        normalized_delta_chunks.append(pad_dim(normalized_delta_actions))

        pad_fraction = float(pad_mask.mean())
        metadata["source"].append(ep_info.source)
        metadata["dataset_index"].append(ep_info.dataset_index)
        metadata["episode_index"].append(ep_info.episode_index)
        metadata["frame_index"].append(frame_idx)
        metadata["length"].append(ep_info.length)
        metadata["task"].append(ep_info.task)
        metadata["response"].append(str(df["response"].iloc[frame_idx]) if "response" in df else ep_info.response)
        metadata["chunk_pad_fraction"].append(pad_fraction)
        metadata["phase"].append(frame_idx / max(ep_info.length - 1, 1))

        if n % 1000 == 0:
            LOGGER.info("sampled %d/%d chunks", n, len(sampled))

    arrays = {
        "absolute": np.stack(absolute_chunks, axis=0),
        "raw_ee_delta": np.stack(delta_chunks, axis=0),
        "normalized_ee_delta": np.stack(normalized_delta_chunks, axis=0),
    }
    return arrays, metadata


def flatten_chunks(chunks: np.ndarray) -> np.ndarray:
    return chunks.reshape(chunks.shape[0], -1).astype(np.float32)


def xyz_only_chunks(chunks: np.ndarray, pose_slices: list[list[int]]) -> np.ndarray:
    dims: list[int] = []
    for start, end in pose_slices:
        if end - start < 3:
            raise ValueError(f"Pose slice {[start, end]} is too short for xyz extraction")
        dims.extend([start, start + 1, start + 2])
    if not dims:
        raise ValueError("--xyz_only requires policy.action_delta_pose_slices")
    return chunks[:, :, dims]


def source_metrics(x: np.ndarray, labels: np.ndarray, pca_dims: int) -> dict[str, float]:
    n_components = min(pca_dims, x.shape[0] - 1, x.shape[1])
    x_pca = PCA(n_components=n_components, random_state=0).fit_transform(StandardScaler().fit_transform(x))
    result: dict[str, float] = {}
    if len(np.unique(labels)) > 1:
        result["source_silhouette_pca"] = float(silhouette_score(x_pca, labels))
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear"),
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        scores = cross_val_score(clf, x_pca, labels, cv=cv)
        result["source_linear_probe_acc_mean"] = float(scores.mean())
        result["source_linear_probe_acc_std"] = float(scores.std())
    return result


def scatter_plot(
    coords: np.ndarray,
    labels: list[Any],
    *,
    title: str,
    path: Path,
    alpha: float = 0.55,
    size: float = 7.0,
) -> None:
    labels_arr = np.asarray(labels)
    unique = list(dict.fromkeys(labels_arr.tolist()))
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    for i, label in enumerate(unique):
        mask = labels_arr == label
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size, alpha=alpha, label=str(label), color=cmap(i % 20))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    if len(unique) <= 20:
        ax.legend(markerscale=2.0, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def line_hist(values: list[float], labels: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4), dpi=180)
    labels_arr = np.asarray(labels)
    values_arr = np.asarray(values, dtype=float)
    for source in ["human", "robot"]:
        mask = labels_arr == source
        ax.hist(values_arr[mask], bins=30, alpha=0.55, label=source)
    ax.set_xlabel("frame_index / (episode_length - 1)")
    ax.set_ylabel("sampled chunks")
    ax.set_title("Sampled chunk start phase")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_metadata_csv(path: Path, metadata: dict[str, list[Any]]) -> None:
    keys = list(metadata)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for i in range(len(metadata[keys[0]])):
            writer.writerow({key: metadata[key][i] for key in keys})


def visualize_variant(
    name: str,
    chunks: np.ndarray,
    metadata: dict[str, list[Any]],
    output_dir: Path,
    *,
    pca_dims: int,
    tsne_samples: int,
    perplexity: float,
    seed: int,
) -> dict[str, float]:
    x = flatten_chunks(chunks)
    source = np.asarray(metadata["source"])
    response = [short_response(x) for x in metadata["response"]]

    variant_dir = output_dir / name
    variant_dir.mkdir(parents=True, exist_ok=True)

    metrics = source_metrics(x, source, pca_dims=pca_dims)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    pca2 = PCA(n_components=2, random_state=seed).fit_transform(x_scaled)
    scatter_plot(pca2, source.tolist(), title=f"{name} PCA2 by source", path=variant_dir / "pca2_by_source.png")
    scatter_plot(pca2, response, title=f"{name} PCA2 by response", path=variant_dir / "pca2_by_response.png")

    n_pca = min(pca_dims, x.shape[0] - 1, x.shape[1])
    x_pca = PCA(n_components=n_pca, random_state=seed).fit_transform(x_scaled)
    if x_pca.shape[0] > tsne_samples:
        rng = np.random.default_rng(seed)
        keep = rng.choice(x_pca.shape[0], size=tsne_samples, replace=False)
        x_tsne_input = x_pca[keep]
        source_tsne = source[keep].tolist()
        response_tsne = [response[i] for i in keep]
    else:
        x_tsne_input = x_pca
        source_tsne = source.tolist()
        response_tsne = response

    tsne_perplexity = min(perplexity, max(5.0, (x_tsne_input.shape[0] - 1) / 3))
    tsne = TSNE(
        n_components=2,
        perplexity=tsne_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(x_tsne_input)
    scatter_plot(tsne, source_tsne, title=f"{name} t-SNE by source", path=variant_dir / "tsne_by_source.png")
    scatter_plot(tsne, response_tsne, title=f"{name} t-SNE by response", path=variant_dir / "tsne_by_response.png")

    np.savez_compressed(
        variant_dir / "action_chunks.npz",
        chunks=chunks,
        flattened=x,
        pca2=pca2,
        source=source,
        response=np.asarray(metadata["response"], dtype=object),
        episode_index=np.asarray(metadata["episode_index"]),
        frame_index=np.asarray(metadata["frame_index"]),
        phase=np.asarray(metadata["phase"], dtype=np.float32),
    )
    return metrics


def short_response(value: Any) -> str:
    text = str(value)
    mapping = {
        "pick a soda can or bottle with the right hand and place it in the plastic bin": "pick_soda_can_or_bottle",
        "pick a dynamixel box with the right hand and place it in the plastic bin": "pick_dynamixel_box",
        "pick a cube with the right hand and place it in the plastic bin": "pick_cube",
        "pour chocolate from the bottle into the cup": "pour_chocolate",
    }
    return mapping.get(text, text[:48])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_json(args.config_path)
    episode_infos, _ = load_episode_infos(cfg)
    LOGGER.info("loaded %d training episodes", len(episode_infos))

    arrays, metadata = build_action_arrays(
        cfg,
        episode_infos,
        num_chunks=args.num_chunks,
        seed=args.seed,
        sampling_mode=args.sampling_mode,
    )
    pose_slices = [[int(a), int(b)] for a, b in cfg["policy"].get("action_delta_pose_slices", [])]
    if args.xyz_only:
        arrays = {f"{name}_xyz": xyz_only_chunks(chunks, pose_slices) for name, chunks in arrays.items()}

    write_metadata_csv(args.output_dir / "sampled_chunks.csv", metadata)
    line_hist(metadata["phase"], metadata["source"], args.output_dir / "sampled_phase_by_source.png")

    summary: dict[str, Any] = {
        "config_path": str(args.config_path),
        "num_chunks": args.num_chunks,
        "sampling_mode": args.sampling_mode,
        "xyz_only": bool(args.xyz_only),
        "seed": args.seed,
        "source_counts": {k: int(v) for k, v in zip(*np.unique(metadata["source"], return_counts=True))},
        "response_counts": {
            str(k): int(v) for k, v in zip(*np.unique([short_response(x) for x in metadata["response"]], return_counts=True))
        },
        "variants": {},
    }

    for name, chunks in arrays.items():
        LOGGER.info("visualizing %s chunks with shape %s", name, chunks.shape)
        metrics = visualize_variant(
            name,
            chunks,
            metadata,
            args.output_dir,
            pca_dims=args.pca_dims,
            tsne_samples=args.tsne_samples,
            perplexity=args.perplexity,
            seed=args.seed,
        )
        summary["variants"][name] = {
            **metrics,
            "mean_abs_value": float(np.mean(np.abs(chunks))),
            "std": float(np.std(chunks)),
            "max_abs_value": float(np.max(np.abs(chunks))),
        }

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    LOGGER.info("wrote %s", args.output_dir)


if __name__ == "__main__":
    main()
