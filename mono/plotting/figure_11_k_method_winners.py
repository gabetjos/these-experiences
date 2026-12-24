from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from mono.core.io import load_bundle

from ._shared import save_figure


COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")
MARKERS = ("o", "s", "^", "D", "P", "X")
SHORT_LABELS = ("TLS-ESPRIT", "Vanilla", "VarPro", "Full", "BlockDiag", "Diag")


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, _ = load_bundle(data_path)
    errors = np.median(arrays["tau_md"], axis=3) / float(arrays["rho"])
    method_count, snr_count, delta_count = errors.shape
    winners = [[[] for _ in range(delta_count)] for _ in range(snr_count)]
    for i in range(snr_count):
        for j in range(delta_count):
            values = errors[:, i, j]
            finite = np.isfinite(values) & (values > 0)
            if np.sum(finite) < 2:
                continue
            indices = np.where(finite)[0]
            finite_values = values[finite]
            best = float(np.min(finite_values))
            top = finite_values <= 1.10 * best
            top_indices = indices[top]
            if top_indices.size == np.sum(finite):
                continue
            outsiders = finite_values[~top]
            if outsiders.size and np.min(outsiders) / best >= 1.25:
                winners[i][j] = list(top_indices)

    background = -np.log10(np.maximum(np.nanmin(errors, axis=0), 1e-300))
    finite_background = background[np.isfinite(background)]
    vmin, vmax = np.nanpercentile(finite_background, [5, 95])
    scale = 1.3
    layouts = {
        1: [(0.0, 0.0)],
        2: [(-0.18, 0.0), (0.18, 0.0)],
        3: [(-0.18, 0.18), (0.18, 0.18), (0.0, -0.18)],
        4: [(-0.18, 0.18), (0.18, 0.18), (-0.18, -0.18), (0.18, -0.18)],
        5: [(-0.18, 0.18), (0.18, 0.18), (0.0, 0.0), (-0.18, -0.18), (0.18, -0.18)],
        6: [(-0.18, 0.18), (0.0, 0.18), (0.18, 0.18), (-0.18, -0.18), (0.0, -0.18), (0.18, -0.18)],
    }
    rc = {
        "font.size": 10 * scale,
        "axes.labelsize": 12 * scale,
        "xtick.labelsize": 10 * scale,
        "ytick.labelsize": 10 * scale,
        "legend.fontsize": 10 * scale,
    }
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(10.4, 6.4), constrained_layout=True)
        image = ax.imshow(background, origin="lower", aspect="auto", interpolation="nearest", cmap="Greys_r", vmin=vmin, vmax=vmax, rasterized=True)
        ax.set_xticks(np.arange(delta_count))
        ax.set_xticklabels([f"{value:g}" for value in arrays["delta_rho"]], rotation=45, ha="right")
        ax.set_yticks(np.arange(snr_count))
        ax.set_yticklabels([f"{value:g}" for value in arrays["snr_db"]])
        ax.set_xticks(np.arange(-0.5, delta_count, 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, snr_count, 1.0), minor=True)
        ax.grid(which="minor", color="#cfcfcf", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(snr_count):
            for j in range(delta_count):
                group = winners[i][j]
                if not group:
                    continue
                for method, (dx, dy) in zip(group, layouts[len(group)]):
                    ax.scatter(j + dx, i + dy, s=90, c=COLORS[method], marker=MARKERS[method], edgecolors="white", linewidths=0.9, zorder=3)
        ax.set_xlabel(r"$\Delta/\rho$")
        ax.set_ylabel("SNR (dB)")
        handles = [
            Line2D([0], [0], marker=MARKERS[index], linestyle="None", markersize=8, markerfacecolor=COLORS[index], markeredgecolor="white", markeredgewidth=0.9, label=SHORT_LABELS[index])
            for index in range(method_count)
        ]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.05, 1.0), borderaxespad=0.0, frameon=True)
        colorbar = fig.colorbar(image, ax=ax, pad=0.02)
        colorbar.set_label(r"$-\log_{10}(md(\hat{\tau},\tau_\star)/\rho)$", fontsize=11 * scale)
        colorbar.ax.tick_params(labelsize=9 * scale)
        return save_figure(fig, output_path)
