#!/usr/bin/env python3
"""Visualize PH2D human/robot action chunks by DCT frequency band with t-SNE.

This script complements `analyze_dct_action_frequency.py`: instead of nearest
neighbor metrics, it makes source/task scatter plots for raw chunks and several
DCT frequency bands.  It is meant for visually checking whether low-frequency
action features mix human/robot better than high-frequency features.

Example:

/data/OpenTau/.venv/bin/python claude/ph2d/visualize_dct_action_tsne.py \
  --root /data/ph2d/duzetao/ph2d_20dim_pa_v21_h2r_mvm10_global_response \
  --output-dir /data/prework/experiments/ph2d_dct_tsne_v0/fullish \
  --representation ee_delta \
  --chunk-size 50 \
  --max-episodes-per-source 96 \
  --max-starts-per-episode 32 \
  --max-tsne-points 2000 \
  --sample-start-mask-key alignment.has_real_image_start
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from opentau.datasets.utils import load_info

from claude.ph2d.analyze_dct_action_frequency import (
    _dct_time,
    _feature_names,
    _flatten_band,
    _markdown_table,
    _read_episode_rows,
    _sample_chunks_for_source,
)


DEFAULT_BOUNDARIES = [1, 4, 8, 16, 32]
DEFAULT_BAND_NAMES = ["dc", "very_low", "low", "mid", "mid_high", "high"]


def _make_frequency_bands(chunk_size: int, boundaries: list[int] | None = None) -> dict[str, slice]:
    """Return 6 non-overlapping DCT bands covering `[0, chunk_size)`.

    Default for 50-step chunks:
    - dc: 0
    - very_low: 1..3
    - low: 4..7
    - mid: 8..15
    - mid_high: 16..31
    - high: 32..49
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    raw_boundaries = list(DEFAULT_BOUNDARIES if boundaries is None else boundaries)
    clipped = [0]
    for value in raw_boundaries:
        value = int(value)
        if value <= clipped[-1]:
            continue
        if value >= chunk_size:
            break
        clipped.append(value)
    if clipped[-1] != chunk_size:
        clipped.append(chunk_size)
    if len(clipped) - 1 > len(DEFAULT_BAND_NAMES):
        raise ValueError(f"At most {len(DEFAULT_BAND_NAMES)} frequency bands are supported; got {len(clipped) - 1}")
    names = DEFAULT_BAND_NAMES[: len(clipped) - 1]
    return {name: slice(start, stop) for name, start, stop in zip(names, clipped[:-1], clipped[1:], strict=True)}


def _short_response(value: Any) -> str:
    text = str(value)
    mapping = {
        "pick a soda can or bottle with the right hand and place it in the plastic bin": "pick_soda_or_bottle",
        "pick a dynamixel box with the right hand and place it in the plastic bin": "pick_dynamixel_box",
        "pick a cube with the right hand and place it in the plastic bin": "pick_cube",
        "pour chocolate from the bottle into the cup": "pour_chocolate",
    }
    return mapping.get(text, text[:54])


def _balanced_source_response_indices(meta: pd.DataFrame, max_rows: int | None, rng: np.random.Generator) -> np.ndarray:
    """Sample rows while preserving source/response groups as much as possible."""
    if max_rows is None or max_rows <= 0 or len(meta) <= max_rows:
        return np.arange(len(meta), dtype=np.int64)
    group_indices = []
    for _, group in meta.groupby(["source", "response"], dropna=False):
        group_indices.append(group.index.to_numpy(dtype=np.int64))
    if not group_indices:
        return np.arange(min(len(meta), max_rows), dtype=np.int64)

    selected: list[int] = []
    per_group = max(1, max_rows // len(group_indices))
    remainder = max_rows - per_group * len(group_indices)
    for group_pos, indices in enumerate(group_indices):
        quota = per_group + (1 if group_pos < remainder else 0)
        take = min(quota, len(indices))
        if take > 0:
            selected.extend(rng.choice(indices, size=take, replace=False).astype(int).tolist())

    if len(selected) < max_rows:
        selected_set = set(selected)
        remaining = np.asarray([idx for idx in range(len(meta)) if idx not in selected_set], dtype=np.int64)
        if len(remaining):
            fill = min(max_rows - len(selected), len(remaining))
            selected.extend(rng.choice(remaining, size=fill, replace=False).astype(int).tolist())

    selected = selected[:max_rows]
    return np.asarray(sorted(selected), dtype=np.int64)


def _feature_matrix_for_variant(
    *,
    name: str,
    chunks: np.ndarray,
    coeffs: np.ndarray,
    bands: dict[str, slice],
) -> np.ndarray:
    if name == "raw":
        return chunks.reshape(chunks.shape[0], -1)
    if name == "dc_to_low":
        stop = bands["low"].stop if "low" in bands else bands[list(bands)[-1]].stop
        return _flatten_band(coeffs, slice(0, stop))
    if name not in bands:
        raise KeyError(f"Unknown feature variant {name!r}; available bands={list(bands)}")
    return _flatten_band(coeffs, bands[name])


def _fit_tsne_features(
    features: np.ndarray,
    *,
    seed: int,
    pca_dims: int,
    perplexity: float,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    n_pca = min(int(pca_dims), scaled.shape[0] - 1, scaled.shape[1])
    if n_pca < 2:
        reduced = scaled
        pca2 = scaled[:, :2] if scaled.shape[1] >= 2 else np.pad(scaled, ((0, 0), (0, 2 - scaled.shape[1])))
    else:
        pca = PCA(n_components=n_pca, random_state=seed)
        reduced = pca.fit_transform(scaled)
        pca2 = reduced[:, :2]
    tsne_perplexity = min(float(perplexity), max(5.0, (len(features) - 1) / 3.0))
    coords = TSNE(
        n_components=2,
        perplexity=tsne_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(reduced)
    return coords, pca2


def _source_metrics(features: np.ndarray, source: np.ndarray, *, seed: int, pca_dims: int) -> dict[str, float]:
    labels = LabelEncoder().fit_transform(source)
    if len(np.unique(labels)) < 2 or len(features) < 10:
        return {"source_silhouette": float("nan"), "source_logreg_cv_accuracy": float("nan")}
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    n_pca = min(int(pca_dims), scaled.shape[0] - 1, scaled.shape[1])
    if n_pca >= 2:
        reduced = PCA(n_components=n_pca, random_state=seed).fit_transform(scaled)
    else:
        reduced = scaled
    try:
        silhouette = float(silhouette_score(reduced, labels))
    except ValueError:
        silhouette = float("nan")
    min_count = int(np.min(np.bincount(labels)))
    if min_count < 2:
        accuracy = float("nan")
    else:
        cv = StratifiedKFold(n_splits=min(5, min_count), shuffle=True, random_state=seed)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        )
        accuracy = float(np.mean(cross_val_score(model, reduced, labels, cv=cv, scoring="accuracy")))
    return {"source_silhouette": silhouette, "source_logreg_cv_accuracy": accuracy}


def _scatter_by_label(coords: np.ndarray, labels: list[str], *, title: str, output_path: Path) -> None:
    unique = list(dict.fromkeys(labels))
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    for idx, label in enumerate(unique):
        mask = np.asarray([value == label for value in labels], dtype=bool)
        ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.68, label=label, color=cmap(idx % 20))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(alpha=0.16)
    if len(unique) <= 12:
        ax.legend(markerscale=2.0, fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_panel_by_source(panel: dict[str, np.ndarray], source: list[str], output_path: Path, title: str) -> None:
    names = list(panel)
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False)
    colors = {"human": "#1f77b4", "robot": "#d62728"}
    source_arr = np.asarray(source)
    for ax, name in zip(axes.flat, names, strict=False):
        coords = panel[name]
        for source_name in ["human", "robot"]:
            mask = source_arr == source_name
            ax.scatter(coords[mask, 0], coords[mask, 1], s=7, alpha=0.6, label=source_name, color=colors.get(source_name))
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(alpha=0.12)
    for ax in axes.flat[len(names) :]:
        ax.axis("off")
    axes.flat[0].legend(markerscale=2.0, fontsize=8, frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_metric_bars(metrics: pd.DataFrame, output_path: Path) -> None:
    if metrics.empty:
        return
    order = metrics["variant"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, column, title in [
        (axes[0], "source_silhouette", "source silhouette (lower means more mixed)"),
        (axes[1], "source_logreg_cv_accuracy", "source linear accuracy (lower means more mixed)"),
    ]:
        ax.bar(order, metrics[column].astype(float).to_numpy(), color="#4c78a8")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--state-key", default="observation.state")
    parser.add_argument("--response-key", default="response")
    parser.add_argument("--representation", choices=["absolute", "ee_delta"], default="ee_delta")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--boundaries", default="1,4,8,16,32")
    parser.add_argument("--sample-start-mask-key", default="alignment.has_real_image_start")
    parser.add_argument("--max-episodes-per-source", type=int, default=96)
    parser.add_argument("--max-starts-per-episode", type=int, default=32)
    parser.add_argument("--max-tsne-points", type=int, default=2000)
    parser.add_argument("--max-response-panels", type=int, default=6)
    parser.add_argument("--pca-dims", type=int, default=50)
    parser.add_argument("--perplexity", type=float, default=35.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output_dir = args.output_dir
    plots_dir = output_dir / "plots"
    tables_dir = output_dir / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    info = load_info(args.root)
    feature_names = _feature_names(info, args.action_key, dim=20)
    episodes = _read_episode_rows(args.root)
    human_episodes = episodes[episodes["alignment_source_type"].astype(str) == "human"]["episode_index"].astype(int).tolist()
    robot_episodes = episodes[episodes["alignment_source_type"].astype(str) == "robot"]["episode_index"].astype(int).tolist()
    if not human_episodes or not robot_episodes:
        raise ValueError(f"Need both human and robot episodes, got human={len(human_episodes)} robot={len(robot_episodes)}")

    human = _sample_chunks_for_source(
        root=args.root,
        source="human",
        episode_indices=human_episodes,
        action_key=args.action_key,
        state_key=args.state_key,
        response_key=args.response_key,
        sample_start_mask_key=args.sample_start_mask_key,
        chunk_size=args.chunk_size,
        max_episodes=args.max_episodes_per_source,
        max_starts=args.max_starts_per_episode,
        rng=rng,
        episode_metadata=episodes,
    )
    human_target_episodes = (
        human.metas["target_robot_episode"].dropna().astype(int).loc[lambda series: series >= 0].drop_duplicates().tolist()
        if "target_robot_episode" in human.metas.columns
        else []
    )
    robot = _sample_chunks_for_source(
        root=args.root,
        source="robot",
        episode_indices=robot_episodes,
        action_key=args.action_key,
        state_key=args.state_key,
        response_key=args.response_key,
        sample_start_mask_key=None,
        chunk_size=args.chunk_size,
        max_episodes=args.max_episodes_per_source,
        max_starts=args.max_starts_per_episode,
        rng=rng,
        episode_metadata=episodes,
        required_episodes=human_target_episodes,
    )

    human_chunks = human.delta if args.representation == "ee_delta" else human.absolute
    robot_chunks = robot.delta if args.representation == "ee_delta" else robot.absolute
    chunks = np.concatenate([human_chunks, robot_chunks], axis=0)
    meta = pd.concat([human.metas, robot.metas], axis=0, ignore_index=True)
    meta["response_short"] = meta["response"].map(_short_response)

    selected = _balanced_source_response_indices(meta, args.max_tsne_points, rng)
    chunks = chunks[selected]
    meta = meta.iloc[selected].reset_index(drop=True)
    coeffs = _dct_time(chunks)
    boundaries = [int(value) for value in str(args.boundaries).split(",") if value.strip()]
    bands = _make_frequency_bands(args.chunk_size, boundaries=boundaries)

    variants = ["raw", "dc_to_low", *bands.keys()]
    coords_by_variant: dict[str, np.ndarray] = {}
    pca_by_variant: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    source_labels = meta["source"].astype(str).tolist()
    response_labels = meta["response_short"].astype(str).tolist()

    for variant in variants:
        features = _feature_matrix_for_variant(name=variant, chunks=chunks, coeffs=coeffs, bands=bands)
        coords, pca2 = _fit_tsne_features(features, seed=args.seed, pca_dims=args.pca_dims, perplexity=args.perplexity)
        coords_by_variant[variant] = coords
        pca_by_variant[variant] = pca2
        metric_rows.append({"variant": variant, "feature_dim": features.shape[1], **_source_metrics(features, meta["source"].astype(str).to_numpy(), seed=args.seed, pca_dims=args.pca_dims)})

        _scatter_by_label(
            coords,
            source_labels,
            title=f"{args.representation} {variant}: t-SNE by source",
            output_path=plots_dir / f"tsne_{variant}_by_source.png",
        )
        _scatter_by_label(
            coords,
            response_labels,
            title=f"{args.representation} {variant}: t-SNE by response",
            output_path=plots_dir / f"tsne_{variant}_by_response.png",
        )

    _plot_panel_by_source(
        coords_by_variant,
        source_labels,
        plots_dir / "tsne_all_variants_by_source.png",
        title=f"{args.representation}: raw and DCT-band t-SNE by source",
    )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(tables_dir / "source_separability_metrics.csv", index=False)
    _plot_metric_bars(metrics, plots_dir / "source_separability_metrics.png")

    response_counts = meta["response_short"].value_counts()
    top_responses = response_counts.head(args.max_response_panels).index.tolist()
    panel_rows = []
    for response in top_responses:
        mask = meta["response_short"].astype(str).to_numpy() == response
        if int(mask.sum()) < 20:
            continue
        response_dir = plots_dir / "by_response"
        response_dir.mkdir(exist_ok=True)
        panel = {variant: coords[mask] for variant, coords in coords_by_variant.items()}
        response_sources = meta.loc[mask, "source"].astype(str).tolist()
        safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in response)[:80]
        _plot_panel_by_source(
            panel,
            response_sources,
            response_dir / f"tsne_{safe_name}_by_source.png",
            title=f"{args.representation}: {response}",
        )
        panel_rows.append({"response_short": response, "points": int(mask.sum())})

    meta.to_csv(tables_dir / "sampled_points.csv", index=False)
    pd.DataFrame(panel_rows).to_csv(tables_dir / "response_panels.csv", index=False)
    np.savez_compressed(
        output_dir / "tsne_embeddings.npz",
        variants=np.asarray(variants, dtype=object),
        source=meta["source"].astype(str).to_numpy(),
        response=meta["response"].astype(str).to_numpy(),
        response_short=meta["response_short"].astype(str).to_numpy(),
        episode_index=meta["episode_index"].astype(int).to_numpy(),
        start_index=meta["start_index"].astype(int).to_numpy(),
        **{f"tsne_{variant}": coords for variant, coords in coords_by_variant.items()},
        **{f"pca2_{variant}": coords for variant, coords in pca_by_variant.items()},
    )

    manifest = {
        "root": str(args.root),
        "output_dir": str(output_dir),
        "representation": args.representation,
        "chunk_size": args.chunk_size,
        "boundaries": boundaries,
        "bands": {name: [band.start, band.stop] for name, band in bands.items()},
        "variants": variants,
        "human_chunks_sampled": int(len(human.metas)),
        "robot_chunks_sampled": int(len(robot.metas)),
        "tsne_points": int(len(meta)),
        "feature_names": feature_names,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = [
        "# PH2D DCT Action t-SNE",
        "",
        f"- root: `{args.root}`",
        f"- representation: `{args.representation}`",
        f"- sampled human chunks before t-SNE cap: `{len(human.metas)}`",
        f"- sampled robot chunks before t-SNE cap: `{len(robot.metas)}`",
        f"- t-SNE points: `{len(meta)}`",
        f"- bands: `{manifest['bands']}`",
        "",
        "## Source Separability Metrics",
        "",
        _markdown_table(metrics),
        "",
        "Lower source silhouette / lower source linear accuracy means human and robot are more mixed in that feature space.",
        "",
        "## Plots To Inspect First",
        "",
        "- `plots/tsne_all_variants_by_source.png`: one panel comparing raw and all DCT bands by source.",
        "- `plots/source_separability_metrics.png`: numeric separability summary.",
        "- `plots/tsne_low_by_source.png` and `plots/tsne_high_by_source.png`: direct low/high comparison.",
        "- `plots/tsne_*_by_response.png`: same embeddings colored by task/response.",
        "- `plots/by_response/*.png`: per-task panels, usually more meaningful than global t-SNE.",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
