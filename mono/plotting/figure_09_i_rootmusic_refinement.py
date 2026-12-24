from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mono.core.io import load_bundle

from ._shared import MARKERS, save_figure


def plot(data_path: Path, output_path: Path) -> Path:
    arrays, metadata = load_bundle(data_path)
    snr = arrays["snr_db"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(snr, np.mean(arrays["crb_rmse"], axis=1), "--", marker=MARKERS[0], color="black", label=r"CRB ($\tau$)")
    for index, method in enumerate(metadata["methods"]):
        ax.plot(snr, np.mean(arrays["tau_rmse"][index], axis=1), marker=MARKERS[index + 1], label=method)
    ax.set_yscale("log")
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.8)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.6)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel(r"$\tau$ RMSE")
    ax.set_xticks(snr)
    ax.legend()
    return save_figure(fig, output_path)
