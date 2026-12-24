from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mono.core.io import load_bundle

from ._shared import save_figure


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, metadata = load_bundle(data_path)
    sigma_index = int(np.argmin(np.abs(arrays["sigmas"] - metadata["plotted_sigma"])))
    means = np.mean(arrays["relative_errors"][sigma_index], axis=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    ax.plot(arrays["B_values"], means[:, 0], marker="o", label=r"amp/$\tau$ block-diag")
    ax.plot(arrays["B_values"], means[:, 1], marker="s", label="diag")
    ax.set_yscale("log")
    ax.set_title(rf"Gaussian ($\sigma={metadata['plotted_sigma']}$)")
    ax.set_xlabel(r"$B=N/T$")
    ax.set_ylabel(r"$\|H_{\mathrm{jacobian}}-P\|_F^2/\|H_{\mathrm{jacobian}}\|_F^2$")
    ax.grid(True, which="both", linestyle=":", alpha=0.8)
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    return save_figure(fig, output_path)
