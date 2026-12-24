from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mono.core.io import load_bundle

from ._shared import save_figure


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, metadata = load_bundle(data_path)
    styles = ("-", "--", "-.")
    markers = ("v", "P", "*")
    fig, ax = plt.subplots(figsize=(7, 5))
    for method_index, method in enumerate(metadata["methods"]):
        values = arrays["basin_radius"][method_index]
        q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
        ax.plot(arrays["N_values"], median, marker=markers[method_index], linestyle=styles[method_index], linewidth=2, label=method)
        ax.fill_between(arrays["N_values"], q25, q75, alpha=0.2)
    ax.set_xlabel(r"$B=N/T$")
    labels = []
    for N in arrays["N_values"]:
        fraction = Fraction(int(N), int(metadata["T"]))
        labels.append(rf"$\frac{{{fraction.numerator}}}{{{fraction.denominator}}}$" if fraction.denominator != 1 else rf"${fraction.numerator}$")
    ax.set_xticks(arrays["N_values"], labels, ha="right")
    ax.set_ylabel("Basin size (RMSE on torus)")
    ax.grid(True, ls=":")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, output_path)
