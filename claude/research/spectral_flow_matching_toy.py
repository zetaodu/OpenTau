#!/usr/bin/env python3
"""Toy experiments for spectral-decoupled flow matching.

The goal is deliberately narrow: test whether a DCT-domain, frequency-scheduled
flow matching objective can learn simple trajectory distributions, and whether
masking human high-frequency supervision preserves robot-like high-frequency
statistics when human trajectories contain extra jitter.

This script is self-contained.  It follows the standard continuous flow matching
training target:

    x_t = (1 - t) * x_0 + t * x_1
    dx_t = x_1 - x_0

and compares it to hard and smooth spectral schedules in DCT coefficient space.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


Tensor = torch.Tensor
Domain = Literal["human", "robot", "mixed"]


@dataclass
class ToyDataset:
    human_actions: Tensor
    robot_actions: Tensor
    human_coeffs: Tensor
    robot_coeffs: Tensor
    human_modes: Tensor
    robot_modes: Tensor
    dct: "DCT1D"
    low_dim: int


@dataclass
class PathSample:
    x_t: Tensor
    dx_t: Tensor


@dataclass
class Normalizer:
    mean: Tensor
    std: Tensor

    def to(self, device: torch.device | str) -> "Normalizer":
        return Normalizer(mean=self.mean.to(device), std=self.std.to(device))

    def encode(self, x: Tensor) -> Tensor:
        return (x - self.mean.to(x.device, x.dtype)) / self.std.to(x.device, x.dtype)

    def decode(self, x: Tensor) -> Tensor:
        return x * self.std.to(x.device, x.dtype) + self.mean.to(x.device, x.dtype)


class DCT1D:
    """Orthonormal DCT-II matrix and inverse for tensors shaped (B, T, D)."""

    def __init__(self, length: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32):
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")
        self.length = int(length)
        n = torch.arange(length, device=device, dtype=dtype)
        k = torch.arange(length, device=device, dtype=dtype)[:, None]
        mat = torch.sqrt(torch.tensor(2.0 / length, device=device, dtype=dtype)) * torch.cos(
            math.pi * k * (2.0 * n + 1.0) / (2.0 * length)
        )
        mat[0] /= math.sqrt(2.0)
        self.matrix = mat

    def to(self, device: torch.device | str) -> "DCT1D":
        self.matrix = self.matrix.to(device)
        return self

    def dct(self, x: Tensor) -> Tensor:
        return torch.einsum("ij,bjd->bid", self.matrix.to(x.device, x.dtype), x)

    def idct(self, coeffs: Tensor) -> Tensor:
        return torch.einsum("ji,bjd->bid", self.matrix.to(coeffs.device, coeffs.dtype), coeffs)


def split_low_high(x: Tensor, low_dim: int) -> tuple[Tensor, Tensor]:
    return x[:, :low_dim], x[:, low_dim:]


def _sample_modes(n: int, num_modes: int, generator: torch.Generator, device: torch.device) -> Tensor:
    return torch.randint(0, num_modes, (n,), generator=generator, device=device)


def _make_low_templates(num_modes: int, low_dim: int, action_dim: int, device: torch.device) -> Tensor:
    templates = torch.zeros(num_modes, low_dim, action_dim, device=device)
    phase = torch.linspace(0, math.pi, low_dim, device=device)
    for mode in range(num_modes):
        angle = 2.0 * math.pi * mode / max(num_modes, 1)
        direction = torch.tensor([math.cos(angle), math.sin(angle)], device=device)
        if action_dim > 2:
            extra = torch.zeros(action_dim - 2, device=device)
            direction = torch.cat([direction, extra], dim=0)
        direction = direction[:action_dim]
        direction = direction / direction.norm().clamp_min(1e-6)
        amplitude = 1.25 + 0.2 * (mode % 3)
        templates[mode, 0] = amplitude * direction
        if low_dim > 1:
            templates[mode, 1] = 0.55 * torch.roll(direction, shifts=1)
        if low_dim > 2:
            templates[mode, 2] = 0.25 * torch.sin(phase[:low_dim]).mean() * direction
        if low_dim > 3:
            templates[mode, 3:] = 0.08 * torch.randn(low_dim - 3, action_dim, device=device)
    return templates


def _make_high_coeffs(
    n: int,
    horizon: int,
    action_dim: int,
    low_dim: int,
    *,
    domain: Domain,
    generator: torch.Generator,
    device: torch.device,
) -> Tensor:
    high_len = horizon - low_dim
    if high_len <= 0:
        return torch.zeros(n, 0, action_dim, device=device)
    freq = torch.arange(low_dim, horizon, device=device, dtype=torch.float32)[:, None]
    decay = (low_dim / freq).clamp_max(1.0)
    if domain == "robot":
        scale = 0.020 * decay**1.35
        structured = 0.012 * torch.sin(freq * 0.55)[None, :, :] * torch.randn(n, 1, action_dim, generator=generator, device=device)
        noise = torch.randn(n, high_len, action_dim, generator=generator, device=device) * scale[None, :, :]
        return structured + noise
    if domain == "human":
        scale = 0.090 * decay**0.35
        jitter = torch.randn(n, high_len, action_dim, generator=generator, device=device) * scale[None, :, :]
        burst_mask = (torch.rand(n, high_len, 1, generator=generator, device=device) < 0.08).float()
        burst = burst_mask * torch.randn(n, high_len, action_dim, generator=generator, device=device) * 0.08
        return jitter + burst
    raise ValueError(f"Unsupported high-frequency domain {domain!r}")


def generate_spectral_toy_dataset(
    *,
    n_human: int,
    n_robot: int,
    horizon: int = 64,
    action_dim: int = 2,
    low_dim: int = 12,
    num_modes: int = 4,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> ToyDataset:
    """Generate paired-domain trajectory data in DCT coefficient space.

    Low-frequency templates are shared across human and robot domains.  Human
    high-frequency coefficients intentionally contain larger jitter; robot high
    frequencies are smooth and low energy.
    """
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    dct = DCT1D(length=horizon, device=device)
    templates = _make_low_templates(num_modes, low_dim, action_dim, device)
    human_modes = _sample_modes(n_human, num_modes, generator, device)
    robot_modes = _sample_modes(n_robot, num_modes, generator, device)
    human_low = templates[human_modes] + 0.05 * torch.randn(n_human, low_dim, action_dim, generator=generator, device=device)
    robot_low = templates[robot_modes] + 0.05 * torch.randn(n_robot, low_dim, action_dim, generator=generator, device=device)
    human_high = _make_high_coeffs(n_human, horizon, action_dim, low_dim, domain="human", generator=generator, device=device)
    robot_high = _make_high_coeffs(n_robot, horizon, action_dim, low_dim, domain="robot", generator=generator, device=device)
    human_coeffs = torch.cat([human_low, human_high], dim=1)
    robot_coeffs = torch.cat([robot_low, robot_high], dim=1)
    human_actions = dct.idct(human_coeffs)
    robot_actions = dct.idct(robot_coeffs)
    return ToyDataset(
        human_actions=human_actions,
        robot_actions=robot_actions,
        human_coeffs=human_coeffs,
        robot_coeffs=robot_coeffs,
        human_modes=human_modes,
        robot_modes=robot_modes,
        dct=dct,
        low_dim=low_dim,
    )


def _stats_normalizer(x: Tensor, min_std: float = 1e-4) -> Normalizer:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp_min(min_std)
    return Normalizer(mean=mean, std=std)


def _make_training_normalizer(dataset: ToyDataset, *, variant: str, device: torch.device) -> Normalizer:
    if variant == "time_robot":
        return _stats_normalizer(dataset.robot_actions).to(device)
    if variant == "spectral_robot":
        return _stats_normalizer(dataset.robot_coeffs)
    if variant == "spectral_mixed_all":
        return _stats_normalizer(torch.cat([dataset.human_coeffs, dataset.robot_coeffs], dim=0))
    if variant in {"spectral_mixed_masked", "hard_piecewise_masked", "smooth_piecewise_masked"}:
        mixed = torch.cat([dataset.human_coeffs, dataset.robot_coeffs], dim=0)
        low_norm = _stats_normalizer(mixed[:, : dataset.low_dim])
        high_norm = _stats_normalizer(dataset.robot_coeffs[:, dataset.low_dim :])
        mean = torch.cat([low_norm.mean, high_norm.mean], dim=1)
        std = torch.cat([low_norm.std, high_norm.std], dim=1)
        return Normalizer(mean=mean, std=std)
    raise ValueError(f"Unknown variant {variant!r}")


def make_linear_path(x0: Tensor, x1: Tensor, t: Tensor) -> PathSample:
    shape = (x1.shape[0],) + (1,) * (x1.ndim - 1)
    t_view = t.reshape(shape).to(x1.device, x1.dtype)
    x_t = (1.0 - t_view) * x0 + t_view * x1
    dx_t = x1 - x0
    return PathSample(x_t=x_t, dx_t=dx_t)


def make_hard_piecewise_path(x0: Tensor, x1: Tensor, t: Tensor, low_dim: int) -> PathSample:
    shape = (x1.shape[0],) + (1,) * (x1.ndim - 1)
    t_view = t.reshape(shape).to(x1.device, x1.dtype)
    early = t_view < 0.5
    tau_low = torch.where(early, 2.0 * t_view, torch.ones_like(t_view))
    tau_high = torch.where(early, torch.zeros_like(t_view), 2.0 * t_view - 1.0)
    x_t = x0.clone()
    dx_t = torch.zeros_like(x1)
    x_t[:, :low_dim] = (1.0 - tau_low) * x0[:, :low_dim] + tau_low * x1[:, :low_dim]
    x_t[:, low_dim:] = (1.0 - tau_high) * x0[:, low_dim:] + tau_high * x1[:, low_dim:]
    dx_t[:, :low_dim] = torch.where(early, 2.0 * (x1[:, :low_dim] - x0[:, :low_dim]), torch.zeros_like(x1[:, :low_dim]))
    dx_t[:, low_dim:] = torch.where(early, torch.zeros_like(x1[:, low_dim:]), 2.0 * (x1[:, low_dim:] - x0[:, low_dim:]))
    return PathSample(x_t=x_t, dx_t=dx_t)


def _smoothstep(z: Tensor) -> tuple[Tensor, Tensor]:
    z = z.clamp(0.0, 1.0)
    tau = z * z * (3.0 - 2.0 * z)
    d_tau = 6.0 * z * (1.0 - z)
    return tau, d_tau


def make_smooth_piecewise_path(x0: Tensor, x1: Tensor, t: Tensor, low_dim: int) -> PathSample:
    """Smooth overlapping low/high spectral schedule.

    Low frequencies start immediately and mostly finish by t=0.65.
    High frequencies start at t=0.25 and finish by t=1.0.  The overlap avoids a
    discontinuous velocity field at a single switch time.
    """
    shape = (x1.shape[0],) + (1,) * (x1.ndim - 1)
    t_view = t.reshape(shape).to(x1.device, x1.dtype)
    z_low = t_view / 0.65
    z_high = (t_view - 0.25) / 0.75
    tau_low, d_low = _smoothstep(z_low)
    tau_high, d_high = _smoothstep(z_high)
    d_low = d_low / 0.65
    d_high = d_high / 0.75
    x_t = x0.clone()
    dx_t = torch.zeros_like(x1)
    x_t[:, :low_dim] = (1.0 - tau_low) * x0[:, :low_dim] + tau_low * x1[:, :low_dim]
    x_t[:, low_dim:] = (1.0 - tau_high) * x0[:, low_dim:] + tau_high * x1[:, low_dim:]
    dx_t[:, :low_dim] = d_low * (x1[:, :low_dim] - x0[:, :low_dim])
    dx_t[:, low_dim:] = d_high * (x1[:, low_dim:] - x0[:, low_dim:])
    return PathSample(x_t=x_t, dx_t=dx_t)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: Tensor) -> Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(0, math.log(1000.0), half, device=t.device, dtype=t.dtype))
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.proj(emb)


class VelocityMLP(nn.Module):
    def __init__(
        self,
        horizon: int,
        action_dim: int,
        hidden_dim: int = 256,
        time_dim: int = 64,
        num_modes: int = 0,
        mode_dim: int = 32,
    ):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.num_modes = int(num_modes)
        self.time_embed = TimeEmbedding(time_dim)
        self.mode_embed = nn.Embedding(self.num_modes, mode_dim) if self.num_modes > 0 else None
        input_dim = horizon * action_dim + time_dim + (mode_dim if self.mode_embed is not None else 0)
        output_dim = horizon * action_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: Tensor, t: Tensor, mode: Tensor | None = None) -> Tensor:
        flat = x.reshape(x.shape[0], -1)
        emb = self.time_embed(t.to(x.device, x.dtype))
        pieces = [flat, emb]
        if self.mode_embed is not None:
            if mode is None:
                raise ValueError("mode is required when num_modes > 0")
            pieces.append(self.mode_embed(mode.to(x.device).long()))
        out = self.net(torch.cat(pieces, dim=-1))
        return out.reshape_as(x)


def _sample_training_batch(dataset: ToyDataset, batch_size: int, domain_mix: Domain, generator: torch.Generator, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    if domain_mix == "robot":
        idx = torch.randint(0, len(dataset.robot_coeffs), (batch_size,), generator=generator, device=device)
        return dataset.robot_coeffs[idx], torch.ones(batch_size, dtype=torch.bool, device=device), dataset.robot_modes[idx]
    if domain_mix == "human":
        idx = torch.randint(0, len(dataset.human_coeffs), (batch_size,), generator=generator, device=device)
        return dataset.human_coeffs[idx], torch.zeros(batch_size, dtype=torch.bool, device=device), dataset.human_modes[idx]
    if domain_mix == "mixed":
        is_robot = torch.rand(batch_size, generator=generator, device=device) < 0.5
        human_idx = torch.randint(0, len(dataset.human_coeffs), (batch_size,), generator=generator, device=device)
        robot_idx = torch.randint(0, len(dataset.robot_coeffs), (batch_size,), generator=generator, device=device)
        coeffs = torch.where(is_robot[:, None, None], dataset.robot_coeffs[robot_idx], dataset.human_coeffs[human_idx])
        modes = torch.where(is_robot, dataset.robot_modes[robot_idx], dataset.human_modes[human_idx])
        return coeffs, is_robot, modes
    raise ValueError(domain_mix)


def train_model(
    *,
    dataset: ToyDataset,
    variant: str,
    steps: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    seed: int,
    device: torch.device,
) -> tuple[VelocityMLP, Normalizer, list[float]]:
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    horizon, action_dim = dataset.robot_coeffs.shape[1:]
    num_modes = int(max(dataset.human_modes.max().item(), dataset.robot_modes.max().item()) + 1)
    model = VelocityMLP(horizon=horizon, action_dim=action_dim, hidden_dim=hidden_dim, num_modes=num_modes).to(device)
    normalizer = _make_training_normalizer(dataset, variant=variant, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    losses: list[float] = []

    if variant == "time_robot":
        domain_mix = "robot"
        train_space = "time"
        path_kind = "linear"
        high_mask = "all"
    elif variant == "spectral_robot":
        domain_mix = "robot"
        train_space = "spectral"
        path_kind = "linear"
        high_mask = "all"
    elif variant == "spectral_mixed_all":
        domain_mix = "mixed"
        train_space = "spectral"
        path_kind = "linear"
        high_mask = "all"
    elif variant == "spectral_mixed_masked":
        domain_mix = "mixed"
        train_space = "spectral"
        path_kind = "linear"
        high_mask = "robot_only"
    elif variant == "hard_piecewise_masked":
        domain_mix = "mixed"
        train_space = "spectral"
        path_kind = "hard"
        high_mask = "robot_only"
    elif variant == "smooth_piecewise_masked":
        domain_mix = "mixed"
        train_space = "spectral"
        path_kind = "smooth"
        high_mask = "robot_only"
    else:
        raise ValueError(f"Unknown variant {variant!r}")

    for step in range(steps):
        coeffs, is_robot, modes = _sample_training_batch(dataset, batch_size, domain_mix, generator, device)
        x1_raw = dataset.dct.idct(coeffs) if train_space == "time" else coeffs
        x1 = normalizer.encode(x1_raw)
        x0 = torch.randn(x1.shape, generator=generator, device=x1.device, dtype=x1.dtype)
        t = torch.rand(batch_size, generator=generator, device=device)
        if path_kind == "linear":
            sample = make_linear_path(x0, x1, t)
        elif path_kind == "hard":
            sample = make_hard_piecewise_path(x0, x1, t, dataset.low_dim)
        elif path_kind == "smooth":
            sample = make_smooth_piecewise_path(x0, x1, t, dataset.low_dim)
        else:
            raise ValueError(path_kind)

        if train_space == "spectral" and high_mask == "robot_only":
            # For human samples, keep high-frequency target equal to source noise.
            # This gives zero high-frequency velocity and prevents human jitter from
            # entering either the target or the input path for the high block.
            human_mask = ~is_robot
            if bool(human_mask.any()):
                sample.x_t = sample.x_t.clone()
                sample.dx_t = sample.dx_t.clone()
                sample.x_t[human_mask, dataset.low_dim :] = x0[human_mask, dataset.low_dim :]
                sample.dx_t[human_mask, dataset.low_dim :] = 0.0

        pred = model(sample.x_t, t, modes)
        loss_by_entry = (pred - sample.dx_t).square()
        if train_space == "spectral" and high_mask == "robot_only":
            weights = torch.ones_like(loss_by_entry)
            weights[:, dataset.low_dim:] = is_robot[:, None, None].float()
            denom = weights.sum().clamp_min(1.0)
            loss = (loss_by_entry * weights).sum() / denom
        else:
            loss = loss_by_entry.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % max(1, steps // 100) == 0 or step == steps - 1:
            losses.append(float(loss.detach().cpu()))
    return model, normalizer, losses


@torch.no_grad()
def sample_model(
    model: VelocityMLP,
    *,
    variant: str,
    dataset: ToyDataset,
    normalizer: Normalizer,
    num_samples: int,
    num_steps: int,
    seed: int,
    device: torch.device,
    modes: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    generator = torch.Generator(device=device).manual_seed(seed)
    horizon, action_dim = dataset.robot_coeffs.shape[1:]
    train_space = "time" if variant == "time_robot" else "spectral"
    x = torch.randn(num_samples, horizon, action_dim, generator=generator, device=device)
    if modes is None:
        num_modes = int(max(dataset.human_modes.max().item(), dataset.robot_modes.max().item()) + 1)
        modes = torch.arange(num_samples, device=device) % num_modes
    else:
        modes = modes.to(device).long()
    dt = 1.0 / float(num_steps)
    for step in range(num_steps):
        t = torch.full((num_samples,), step / float(num_steps), device=device)
        x = x + dt * model(x, t, modes)
    decoded = normalizer.decode(x)
    coeffs = dataset.dct.dct(decoded) if train_space == "time" else decoded
    actions = dataset.dct.idct(coeffs)
    return actions, coeffs


def _mean_pairwise_mmd_rbf(x: Tensor, y: Tensor, max_points: int = 1024) -> float:
    x = x.reshape(x.shape[0], -1).detach().cpu()
    y = y.reshape(y.shape[0], -1).detach().cpu()
    if len(x) > max_points:
        x = x[torch.randperm(len(x))[:max_points]]
    if len(y) > max_points:
        y = y[torch.randperm(len(y))[:max_points]]
    z = torch.cat([x, y], dim=0)
    distances = torch.cdist(z, z).square()
    median = torch.median(distances[distances > 0]).clamp_min(1e-6)
    gamma = 1.0 / (2.0 * median)
    k_xx = torch.exp(-gamma * torch.cdist(x, x).square()).mean()
    k_yy = torch.exp(-gamma * torch.cdist(y, y).square()).mean()
    k_xy = torch.exp(-gamma * torch.cdist(x, y).square()).mean()
    return float(k_xx + k_yy - 2.0 * k_xy)


def _mode_templates_from_dataset(dataset: ToyDataset) -> Tensor:
    num_modes = int(max(dataset.human_modes.max().item(), dataset.robot_modes.max().item()) + 1)
    templates = []
    low = torch.cat([dataset.human_coeffs[:, : dataset.low_dim], dataset.robot_coeffs[:, : dataset.low_dim]], dim=0)
    modes = torch.cat([dataset.human_modes, dataset.robot_modes], dim=0)
    for mode in range(num_modes):
        mask = modes == mode
        templates.append(low[mask].mean(dim=0))
    return torch.stack(templates, dim=0)


def _mode_accuracy(dataset: ToyDataset, coeffs: Tensor, modes: Tensor) -> float:
    templates = _mode_templates_from_dataset(dataset).to(coeffs.device, coeffs.dtype)
    low = coeffs[:, : dataset.low_dim]
    distances = torch.cdist(low.reshape(low.shape[0], -1), templates.reshape(templates.shape[0], -1))
    predicted = torch.argmin(distances, dim=1)
    return float((predicted.cpu() == modes.cpu()).float().mean())


def _jerk_energy(actions: Tensor) -> float:
    if actions.shape[1] < 4:
        return float("nan")
    jerk = actions[:, 3:] - 3 * actions[:, 2:-1] + 3 * actions[:, 1:-2] - actions[:, :-3]
    return float(jerk.square().mean().detach().cpu())


def evaluate_samples(dataset: ToyDataset, actions: Tensor, coeffs: Tensor, modes: Tensor | None = None) -> dict[str, float]:
    low = coeffs[:, : dataset.low_dim]
    high = coeffs[:, dataset.low_dim :]
    robot_low = dataset.robot_coeffs[:, : dataset.low_dim]
    robot_high = dataset.robot_coeffs[:, dataset.low_dim :]
    human_low = dataset.human_coeffs[:, : dataset.low_dim]
    human_high = dataset.human_coeffs[:, dataset.low_dim :]
    values = {
        "low_mmd_to_robot": _mean_pairwise_mmd_rbf(low, robot_low),
        "high_mmd_to_robot": _mean_pairwise_mmd_rbf(high, robot_high),
        "low_mmd_to_human": _mean_pairwise_mmd_rbf(low, human_low),
        "high_mmd_to_human": _mean_pairwise_mmd_rbf(high, human_high),
        "high_energy": float(high.square().mean().detach().cpu()),
        "robot_high_energy": float(robot_high.square().mean().detach().cpu()),
        "human_high_energy": float(human_high.square().mean().detach().cpu()),
        "jerk_energy": _jerk_energy(actions),
        "robot_jerk_energy": _jerk_energy(dataset.robot_actions),
        "human_jerk_energy": _jerk_energy(dataset.human_actions),
    }
    if modes is not None:
        values["condition_mode_accuracy"] = _mode_accuracy(dataset, coeffs, modes)
    return values


def _plot_spectrum(dataset: ToyDataset, generated: dict[str, Tensor], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dataset.robot_coeffs.square().mean(dim=(0, 2)).cpu(), label="robot data", linewidth=2)
    ax.plot(dataset.human_coeffs.square().mean(dim=(0, 2)).cpu(), label="human data", linewidth=2)
    for name, coeffs in generated.items():
        ax.plot(coeffs.square().mean(dim=(0, 2)).cpu(), label=name, alpha=0.85)
    ax.axvline(dataset.low_dim - 0.5, color="black", linestyle="--", linewidth=1, label="low/high split")
    ax.set_yscale("log")
    ax.set_xlabel("DCT coefficient index")
    ax.set_ylabel("mean squared coefficient")
    ax.set_title("DCT spectrum: generated vs data")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_trajectories(dataset: ToyDataset, generated_actions: dict[str, Tensor], output_path: Path, num_examples: int = 8) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    t = np.arange(dataset.robot_actions.shape[1])
    for idx in range(min(num_examples, len(dataset.robot_actions))):
        axes[0].plot(t, dataset.robot_actions[idx, :, 0].cpu(), color="#d62728", alpha=0.35)
        axes[0].plot(t, dataset.human_actions[idx, :, 0].cpu(), color="#1f77b4", alpha=0.22)
    axes[0].set_title("Data trajectories dim0: robot red, human blue")
    for name, actions in generated_actions.items():
        for idx in range(min(3, len(actions))):
            axes[1].plot(t, actions[idx, :, 0].cpu(), alpha=0.8, label=name if idx == 0 else None)
    axes[1].set_title("Generated trajectories dim0")
    axes[1].set_xlabel("time")
    for ax in axes:
        ax.grid(alpha=0.2)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_pairwise_trajectory_comparison(
    *,
    robot_actions: Tensor,
    human_actions: Tensor,
    generated_actions: Tensor,
    variant: str,
    output_path: Path,
    dim: int = 0,
    num_examples: int = 12,
) -> None:
    t = np.arange(robot_actions.shape[1])
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, sharey=True)
    panels = [
        ("robot data", robot_actions, "#d62728"),
        ("human data", human_actions, "#1f77b4"),
        (f"generated: {variant}", generated_actions, "#2ca02c"),
    ]
    for ax, (title, actions, color) in zip(axes, panels, strict=True):
        values = actions[:, :, dim].detach().cpu()
        mean = values.mean(dim=0).numpy()
        std = values.std(dim=0).numpy()
        for idx in range(min(num_examples, len(values))):
            ax.plot(t, values[idx].numpy(), color=color, alpha=0.22, linewidth=1.2)
        ax.plot(t, mean, color=color, linewidth=2.4, label="mean")
        ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.14, label="mean +/- std")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, frameon=False, loc="best")
    axes[-1].set_xlabel("time")
    fig.suptitle(f"Pairwise trajectory comparison: {variant}, dim {dim}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _plot_pairwise_spectrum_comparison(
    *,
    robot_coeffs: Tensor,
    human_coeffs: Tensor,
    generated_coeffs: Tensor,
    low_dim: int,
    variant: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    series = [
        ("robot data", robot_coeffs, "#d62728", 2.4),
        ("human data", human_coeffs, "#1f77b4", 2.4),
        (f"generated: {variant}", generated_coeffs, "#2ca02c", 2.6),
    ]
    for label, coeffs, color, linewidth in series:
        energy = coeffs.square().mean(dim=(0, 2)).detach().cpu().numpy()
        ax.plot(energy, label=label, color=color, linewidth=linewidth)
    ax.axvline(low_dim - 0.5, color="black", linestyle="--", linewidth=1, label="low/high split")
    ax.set_yscale("log")
    ax.set_xlabel("DCT coefficient index")
    ax.set_ylabel("mean squared coefficient")
    ax.set_title(f"Pairwise DCT spectrum comparison: {variant}")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def write_pairwise_plots_from_samples(samples_path: Path, output_dir: Path, low_dim: int, *, dim: int = 0) -> list[str]:
    payload = torch.load(samples_path, map_location="cpu", weights_only=False)
    robot_actions = payload["robot_actions"]
    human_actions = payload["human_actions"]
    robot_coeffs = payload["robot_coeffs"]
    human_coeffs = payload["human_coeffs"]
    robot_modes = payload.get("robot_modes")
    human_modes = payload.get("human_modes")
    generated_actions = payload["generated_actions"]
    generated_coeffs = payload["generated_coeffs"]
    generated_modes = payload.get("generated_modes", {})

    trajectory_dir = output_dir / "plots" / "pairwise_trajectories"
    spectrum_dir = output_dir / "plots" / "pairwise_spectra"
    mode_dir = output_dir / "plots" / "pairwise_by_mode"
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    spectrum_dir.mkdir(parents=True, exist_ok=True)
    mode_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for variant, actions in generated_actions.items():
        safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(variant))
        trajectory_path = trajectory_dir / f"{safe_name}.png"
        spectrum_path = spectrum_dir / f"{safe_name}.png"
        _plot_pairwise_trajectory_comparison(
            robot_actions=robot_actions,
            human_actions=human_actions,
            generated_actions=actions,
            variant=str(variant),
            output_path=trajectory_path,
            dim=dim,
        )
        _plot_pairwise_spectrum_comparison(
            robot_coeffs=robot_coeffs,
            human_coeffs=human_coeffs,
            generated_coeffs=generated_coeffs[variant],
            low_dim=low_dim,
            variant=str(variant),
            output_path=spectrum_path,
        )
        written.extend([str(trajectory_path), str(spectrum_path)])
        if robot_modes is not None and human_modes is not None and str(variant) in generated_modes:
            for mode in sorted(set(robot_modes.tolist()) & set(human_modes.tolist())):
                generated_mode_mask = generated_modes[variant] == int(mode)
                if int(generated_mode_mask.sum()) == 0:
                    continue
                mode_path = mode_dir / f"{safe_name}_mode{int(mode)}.png"
                _plot_pairwise_trajectory_comparison(
                    robot_actions=robot_actions[robot_modes == int(mode)],
                    human_actions=human_actions[human_modes == int(mode)],
                    generated_actions=actions[generated_mode_mask],
                    variant=f"{variant} mode {int(mode)}",
                    output_path=mode_path,
                    dim=dim,
                    num_examples=8,
                )
                written.append(str(mode_path))
    return written


def _plot_loss_curves(losses: dict[str, list[float]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, values in losses.items():
        ax.plot(values, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("logged training checkpoint")
    ax.set_ylabel("training loss")
    ax.set_title("Training loss curves")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_empty_"
    headers = list(df.columns)
    rows = [[str(value) for value in row] for row in df.to_numpy()]
    widths = [len(header) for header in headers]
    for row in rows:
        for idx, value in enumerate(row):
            widths[idx] = max(widths[idx], len(value))
    header_line = "| " + " | ".join(header.ljust(widths[idx]) for idx, header in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |"
    row_lines = ["| " + " | ".join(value.ljust(widths[idx]) for idx, value in enumerate(row)) + " |" for row in rows]
    return "\n".join([header_line, sep_line, *row_lines])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plot-from-samples", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-human", type=int, default=4096)
    parser.add_argument("--n-robot", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--action-dim", type=int, default=2)
    parser.add_argument("--low-dim", type=int, default=12)
    parser.add_argument("--num-modes", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--sample-count", type=int, default=2048)
    parser.add_argument("--sample-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--variants",
        default="time_robot,spectral_robot,spectral_mixed_all,spectral_mixed_masked,hard_piecewise_masked,smooth_piecewise_masked",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    plots_dir = output_dir / "plots"
    tables_dir = output_dir / "tables"
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_from_samples is not None:
        written = write_pairwise_plots_from_samples(args.plot_from_samples, output_dir, low_dim=args.low_dim)
        lines = [
            "# Pairwise Plots Regenerated From Samples",
            "",
            f"- samples: `{args.plot_from_samples}`",
            f"- output_dir: `{output_dir}`",
            f"- low_dim: `{args.low_dim}`",
            "",
            "Generated files:",
            "",
            *[f"- `{path}`" for path in written],
        ]
        (output_dir / "pairwise_plot_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    device = torch.device(args.device)
    dataset = generate_spectral_toy_dataset(
        n_human=args.n_human,
        n_robot=args.n_robot,
        horizon=args.horizon,
        action_dim=args.action_dim,
        low_dim=args.low_dim,
        num_modes=args.num_modes,
        seed=args.seed,
        device=device,
    )
    variants = [value.strip() for value in args.variants.split(",") if value.strip()]
    losses: dict[str, list[float]] = {}
    generated_actions: dict[str, Tensor] = {}
    generated_coeffs: dict[str, Tensor] = {}
    generated_modes: dict[str, Tensor] = {}
    rows: list[dict[str, Any]] = []
    sample_modes = (torch.arange(args.sample_count, device=device) % args.num_modes).long()

    for variant in variants:
        model, normalizer, loss_values = train_model(
            dataset=dataset,
            variant=variant,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            seed=args.seed + 17 * len(losses),
            device=device,
        )
        losses[variant] = loss_values
        actions, coeffs = sample_model(
            model,
            variant=variant,
            dataset=dataset,
            normalizer=normalizer,
            num_samples=args.sample_count,
            num_steps=args.sample_steps,
            seed=args.seed + 100 + len(losses),
            device=device,
            modes=sample_modes,
        )
        generated_actions[variant] = actions.detach().cpu()
        generated_coeffs[variant] = coeffs.detach().cpu()
        generated_modes[variant] = sample_modes.detach().cpu()
        metrics = evaluate_samples(
            ToyDataset(
                human_actions=dataset.human_actions.detach().cpu(),
                robot_actions=dataset.robot_actions.detach().cpu(),
                human_coeffs=dataset.human_coeffs.detach().cpu(),
                robot_coeffs=dataset.robot_coeffs.detach().cpu(),
                human_modes=dataset.human_modes.detach().cpu(),
                robot_modes=dataset.robot_modes.detach().cpu(),
                dct=DCT1D(args.horizon),
                low_dim=args.low_dim,
            ),
            generated_actions[variant],
            generated_coeffs[variant],
            generated_modes[variant],
        )
        rows.append({"variant": variant, **metrics})

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(tables_dir / "metrics.csv", index=False)
    pd.DataFrame({name: pd.Series(values) for name, values in losses.items()}).to_csv(tables_dir / "losses.csv", index=False)
    _plot_spectrum(
        ToyDataset(
            human_actions=dataset.human_actions.detach().cpu(),
            robot_actions=dataset.robot_actions.detach().cpu(),
            human_coeffs=dataset.human_coeffs.detach().cpu(),
            robot_coeffs=dataset.robot_coeffs.detach().cpu(),
            human_modes=dataset.human_modes.detach().cpu(),
            robot_modes=dataset.robot_modes.detach().cpu(),
            dct=DCT1D(args.horizon),
            low_dim=args.low_dim,
        ),
        generated_coeffs,
        plots_dir / "dct_spectrum.png",
    )
    _plot_trajectories(
        ToyDataset(
            human_actions=dataset.human_actions.detach().cpu(),
            robot_actions=dataset.robot_actions.detach().cpu(),
            human_coeffs=dataset.human_coeffs.detach().cpu(),
            robot_coeffs=dataset.robot_coeffs.detach().cpu(),
            human_modes=dataset.human_modes.detach().cpu(),
            robot_modes=dataset.robot_modes.detach().cpu(),
            dct=DCT1D(args.horizon),
            low_dim=args.low_dim,
        ),
        generated_actions,
        plots_dir / "trajectories.png",
    )
    _plot_loss_curves(losses, plots_dir / "loss_curves.png")

    torch.save(
        {
            "generated_actions": generated_actions,
            "generated_coeffs": generated_coeffs,
            "generated_modes": generated_modes,
            "robot_actions": dataset.robot_actions.detach().cpu(),
            "human_actions": dataset.human_actions.detach().cpu(),
            "robot_coeffs": dataset.robot_coeffs.detach().cpu(),
            "human_coeffs": dataset.human_coeffs.detach().cpu(),
            "robot_modes": dataset.robot_modes.detach().cpu(),
            "human_modes": dataset.human_modes.detach().cpu(),
        },
        output_dir / "samples.pt",
    )
    write_pairwise_plots_from_samples(output_dir / "samples.pt", output_dir, low_dim=args.low_dim)

    manifest = vars(args).copy()
    manifest["output_dir"] = str(output_dir)
    manifest["device"] = str(device)
    manifest["variants"] = variants
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    best_high = metrics_df.sort_values("high_mmd_to_robot").head(1).iloc[0]["variant"]
    smooth_row = metrics_df[metrics_df["variant"] == "smooth_piecewise_masked"]
    hard_row = metrics_df[metrics_df["variant"] == "hard_piecewise_masked"]
    lines = [
        "# Spectral Flow Matching Toy Experiment",
        "",
        "## What This Tests",
        "",
        "Synthetic trajectories are generated in DCT coefficient space. Human and robot share the same low-frequency intent templates, while human high-frequency coefficients contain stronger jitter. The experiment asks whether spectral masking/scheduling can keep low-frequency diversity while producing robot-like high-frequency detail.",
        "",
        "## Metrics",
        "",
        "- `low_mmd_to_robot`: lower means generated low-frequency coefficients match robot low-frequency distribution.",
        "- `high_mmd_to_robot`: lower means generated high-frequency coefficients match robot high-frequency distribution.",
        "- `high_energy`: should be close to `robot_high_energy`, not `human_high_energy`, for robot deployment.",
        "- `jerk_energy`: should be close to robot jerk, not human jitter.",
        "",
        "## Results",
        "",
        _markdown_table(metrics_df.round(6)),
        "",
        f"- Best high-frequency MMD to robot in this run: `{best_high}`.",
    ]
    if not smooth_row.empty and not hard_row.empty:
        lines.extend(
            [
                f"- hard_piecewise high MMD: `{float(hard_row.iloc[0]['high_mmd_to_robot']):.6f}`.",
                f"- smooth_piecewise high MMD: `{float(smooth_row.iloc[0]['high_mmd_to_robot']):.6f}`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Plots",
            "",
            "- `plots/dct_spectrum.png`: frequency spectrum of data and generated samples.",
            "- `plots/trajectories.png`: generated time-domain trajectories after IDCT.",
            "- `plots/loss_curves.png`: training loss curves.",
            "",
            "## Command",
            "",
            "```bash",
            " ".join(sys.argv),
            "```",
        ]
    )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
