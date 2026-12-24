from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mono.core.io import load_bundle

from ._shared import save_figure


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, metadata = load_bundle(data_path)
    scale = 1.62
    rc = {
        "font.size": 10 * scale,
        "axes.titlesize": 12 * scale,
        "axes.labelsize": 10 * scale,
        "xtick.labelsize": 9 * scale,
        "ytick.labelsize": 9 * scale,
        "legend.fontsize": 10 * scale,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), sharey=True)
        for false_index, (ax, false_count) in enumerate(zip(axes, arrays["false_spike_counts"])):
            for method_index, method in enumerate(metadata["methods"]):
                values = arrays["s_error"][false_index, method_index]
                median = np.nanmedian(values, axis=0)
                q25, q75 = np.nanpercentile(values, [25, 75], axis=0)
                k = np.arange(median.size)
                ax.semilogy(k, median, marker=("o", "s", "^")[method_index], label=method, linewidth=1.6, markersize=4.5)
                ax.fill_between(k, q25, q75, alpha=0.2)
            suffix = "" if false_count == 1 else "s"
            ax.set_title(f"+{int(false_count)} false spike{suffix}")
            ax.set_xlabel("Iteration")
            ax.minorticks_on()
            ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.8)
            ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.6)
        axes[0].set_ylabel(r"S-norm error $\|e_k\|_2$")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=True)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        return save_figure(fig, output_path)
