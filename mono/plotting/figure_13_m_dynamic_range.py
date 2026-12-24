from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mono.core.io import load_bundle

from ._shared import save_figure


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, metadata = load_bundle(data_path)
    linestyles = ("-", "--", "-.", ":")
    markers = ("o", "s", "^", "D")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=False, sharey=False)
    for method_index, (ax, method) in enumerate(zip(axes.ravel(), metadata["methods"])):
        for range_index, dynamic_range in enumerate(arrays["dynamic_ranges"]):
            values = arrays["s_error"][method_index, range_index]
            median = np.nanmedian(values, axis=0)
            q25, q75 = np.nanpercentile(values, [25, 75], axis=0)
            x = np.arange(median.size)
            line, = ax.plot(x, median, label=f"DR={dynamic_range:g}", linestyle=linestyles[range_index], marker=markers[range_index], markevery=max(1, len(x) // 10), markersize=4, linewidth=1.6)
            ax.fill_between(x, q25, q75, color=line.get_color(), alpha=0.18, linewidth=0)
        ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("S-error")
        ax.set_title(f"{method} — Convergence vs Dynamic Range")
        ax.grid(True, which="both", ls=":")
        ax.legend(frameon=True)
    fig.tight_layout()
    return save_figure(fig, output_path)
