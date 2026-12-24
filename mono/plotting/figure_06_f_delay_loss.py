from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mono.core.io import load_bundle

from ._shared import save_figure


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, metadata = load_bundle(data_path)
    d = arrays["d_values"]
    D0, D1 = np.meshgrid(d, d, indexing="xy")
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), squeeze=False)
    for index, N in enumerate(arrays["N_values"]):
        ax = axes.ravel()[index]
        ax.imshow(
            arrays["loss"][index],
            extent=[d[0], d[-1], d[0], d[-1]],
            origin="lower",
            aspect="auto",
        )
        ax.contour(
            D0,
            D1,
            arrays["convex_mask"][index].astype(float),
            levels=[0.5],
            linestyles="--",
            linewidths=1.5,
            colors="white",
        )
        rows, columns = np.where(arrays["minima_mask"][index].astype(bool))
        ax.plot(d[columns], d[rows], linestyle="none", marker="x", markersize=9, markeredgewidth=2, color="white")
        ax.set_title(f"N={int(N)}, T={metadata['T']}, B=N/T={N / metadata['T']:.2f}")
        ax.set_xlabel(r"$\tau_0-\tau_0^\star$")
        ax.set_ylabel(r"$\tau_1-\tau_1^\star$")
        x = np.asarray([d[0], d[-1]])
        ax.plot(x, x, color="red", linewidth=1.0)
        ax.text(0.65 * d[-1], 0.65 * d[-1], r"$\delta\tau_0=\delta\tau_1$", color="red", fontsize=9, rotation=45, ha="left", va="bottom")
        ax.plot(x, -x, color="red", linewidth=1.0, linestyle="--")
        ax.text(0.65 * d[-1], -0.65 * d[-1], r"$\delta\tau_0=-\delta\tau_1$", color="red", fontsize=9, rotation=-45, ha="left", va="top")
    fig.tight_layout()
    return save_figure(fig, output_path)
