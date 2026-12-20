"""Shared visualization helpers for dDTW diagnostics (inspired by demo_SDTW.ipynb)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", "/scratch/yd3245/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _to_2d(tensor, n_len: int, m_len: int, mask_inf: bool = False) -> np.ndarray:
    arr = tensor[0, :n_len, :m_len].detach().cpu().numpy().T
    return np.where(arr >= 1e15, np.nan, arr) if mask_inf else arr


def plot_ddtw_diagnostics(
    core,
    n_len: int,
    m_len: int,
    out_path: Path | str,
    title: str = "dDTW Diagnostics",
) -> Path:
    """Save the 2x2 C, D, E, H matrix grid from ddtw (after backward with store_debug=True)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    panels = [
        ("Local Cost Matrix (C)", _to_2d(core.C_matrix, n_len, m_len)),
        ("Accumulated Cost Matrix (D)", _to_2d(core.D_matrix, n_len, m_len, mask_inf=True)),
        ("Soft Alignment Matrix (E)", _to_2d(core.E_matrix, n_len, m_len)),
        ("Gradient Matrix (H)", _to_2d(core.H_matrix, n_len, m_len)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for ax, (panel_title, mat) in zip(axes.flatten(), panels):
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="gray_r", interpolation="none")
        ax.set_title(panel_title)
        ax.set_xlabel("Audio Frame (n)")
        ax.set_ylabel("Score Frame (m)")
        fig.colorbar(im, ax=ax, fraction=0.03)

    fig.suptitle(title, fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_alignment_overview(
    probs: np.ndarray,
    score_target: np.ndarray,
    cost: np.ndarray,
    path_arr: np.ndarray,
    chroma_names: list[str],
    out_path: Path | str,
    title_prefix: str,
    pred_title: str,
    cost_title: str,
) -> Path:
    """Save 3-panel plot of model chroma predictions, .krn target, and DTW path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)

    im0 = axes[0].imshow(
        probs.T,
        aspect="auto",
        origin="lower",
        cmap="magma",
        vmin=0,
        vmax=max(0.5, float(probs.max())),
    )
    axes[0].set_title(f"{title_prefix} — {pred_title} (N={probs.shape[0]}, {probs.shape[1]})")
    axes[0].set_yticks(range(len(chroma_names)), chroma_names)
    axes[0].set_xlabel("Audio Frame (~23 ms)")
    fig.colorbar(im0, ax=axes[0], fraction=0.02)

    axes[1].imshow(score_target.T, aspect="auto", origin="lower", cmap="Greys", vmin=0, vmax=1)
    axes[1].set_title(f"{title_prefix} — .krn Score Target (M={score_target.shape[0]}, {score_target.shape[1]})")
    axes[1].set_yticks(range(len(chroma_names)), chroma_names)
    axes[1].set_xlabel("Score Frame (0.25 beats)")

    im2 = axes[2].imshow(cost.T, aspect="auto", origin="lower", cmap="viridis")
    axes[2].plot(path_arr[:, 0], path_arr[:, 1], color="red", linewidth=1.5, label="DTW path")
    axes[2].set_title(cost_title)
    axes[2].set_xlabel("Audio Frame")
    axes[2].set_ylabel("Score Frame")
    axes[2].legend(loc="upper left")
    fig.colorbar(im2, ax=axes[2], fraction=0.02)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
