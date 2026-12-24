from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mono.core.io import load_bundle

from ._shared import save_figure


def _learning_rate_order(value: float) -> str:
    """Format a positive learning rate as its nearest power of ten."""
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("learning rate must be finite and strictly positive")
    exponent = int(np.rint(np.log10(value)))
    return f"1e{exponent}"


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, metadata = load_bundle(data_path)
    N = int(metadata["N"])
    method_labels = list(metadata["method_labels"])
    iterations = metadata["refinement_iterations"]
    method_labels = [label.replace("100 iter", f"{iterations} iter") for label in method_labels]
    rho = float(arrays["rho"])
    maps = np.median(-np.log10(np.maximum(arrays["tau_md"] / rho, 1e-300)), axis=3)
    finite = maps[np.isfinite(maps)]
    vmin, vmax = np.nanpercentile(finite, [5, 95]) if finite.size else (0.0, 1.0)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        vmin, vmax = float(np.nanmin(finite)), float(np.nanmax(finite))
    scale = 1.3
    rc = {
        "font.size": 10 * scale,
        "axes.titlesize": 12 * scale,
        "axes.labelsize": 11 * scale,
        "xtick.labelsize": 9 * scale,
        "ytick.labelsize": 9 * scale,
    }
    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad("lightgray")
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.4), sharex=True, sharey=True, constrained_layout=True)
        last = None
        for index, ax in enumerate(axes.ravel()):
            last = ax.imshow(maps[index], origin="lower", aspect="auto", interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
            ax.set_title(method_labels[index], fontsize=12 * scale)
            ax.set_xlabel(r"$\Delta/\rho$", fontsize=11 * scale)
            ax.set_xticks(np.arange(arrays["delta_rho"].size))
            ax.set_xticklabels([f"{value:g}" for value in arrays["delta_rho"]], rotation=45, ha="right", fontsize=9 * scale)
            ax.set_yticks(np.arange(arrays["snr_db"].size))
            ax.set_yticklabels([f"{value:g}" for value in arrays["snr_db"]], fontsize=9 * scale)
            ax.grid(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("SNR (dB)", fontsize=11 * scale)
        colorbar = fig.colorbar(last, ax=axes, shrink=0.92, pad=0.02)
        colorbar.set_label(r"$-\log_{10}\left(md(\hat{\tau},\tau_\star)/\rho\right)$", fontsize=11 * scale)
        colorbar.ax.tick_params(labelsize=9 * scale)
        return save_figure(fig, output_path)
