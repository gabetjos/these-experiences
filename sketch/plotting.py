from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal

from .io import ensure_dir


def _finish(fig, output_path: str | Path) -> Path:
    target = Path(output_path)
    ensure_dir(target.parent)
    fig.tight_layout()
    fig.savefig(target, format="pdf")
    plt.close(fig)
    return target


def copy_as_figure(pdf_path: str | Path) -> Path:
    source = Path(pdf_path)
    target = source.parent / "figure.pdf"
    if source.name != target.name:
        shutil.copyfile(source, target)
    return target


def save_runtime_plot(rows: list[dict[str, float]], output_path: str | Path) -> Path:
    plt.rcParams.update(
        {
            "font.size": 15,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
        }
    )
    n = np.array([float(row["n"]) for row in rows])
    fig = plt.figure(figsize=(10, 7))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.16))
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    legend_ax = fig.add_subplot(grid[1, :])
    legend_ax.set_axis_off()
    fs = 21

    def positive_series(key: str) -> np.ndarray:
        return np.maximum(np.asarray([float(row[key]) for row in rows], dtype=float), 1e-12)

    ax1.set_title("Log-KL vs\nNumber of samples", fontsize=fs)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Number of samples\n(log scale)", fontsize=fs)
    ax1.set_ylabel("KL (log scale)", fontsize=fs)
    ax1.plot(n, positive_series("kl_em"), "o-", label="EM")
    ax1.plot(n, positive_series("kl_kmeans"), "--s", label="KMeans")
    ax1.plot(n, positive_series("kl_omp"), "-.^", label="OMP")
    ax1.plot(n, positive_series("kl_omp_pgd"), ":d", label="OMP+PGD")
    ax1.grid(True, which="both", linestyle=":")
    kl_values = np.asarray(
        [
            max(float(row[key]), 1e-12)
            for row in rows
            for key in ("kl_em", "kl_kmeans", "kl_omp", "kl_omp_pgd")
            if np.isfinite(float(row[key])) and float(row[key]) > 0
        ],
        dtype=float,
    )
    if len(kl_values):
        ax1.set_ylim(min(1e-7, 0.5 * np.min(kl_values)), max(1e-1, 2.0 * np.max(kl_values)))
    else:
        ax1.set_ylim(1e-7, 1e-1)
    ax2.set_title("Execution time vs\nNumber of samples", fontsize=fs)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of samples\n(log scale)", fontsize=fs)
    ax2.set_ylabel("Execution time (s) (log scale)", fontsize=fs)
    ax2.plot(n, [float(row["time_em"]) for row in rows], "o-", label="EM")
    ax2.plot(n, [float(row["time_kmeans"]) for row in rows], "--s", label="KMeans")
    ax2.plot(n, [float(row["time_omp"]) for row in rows], "-.^", label="OMP")
    ax2.plot(n, [float(row["time_omp_pgd"]) for row in rows], ":d", label="OMP+PGD")
    ax2.grid(True, which="both", linestyle=":")
    handles, labels = ax1.get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", ncol=4, fontsize=fs)
    return _finish(fig, output_path)
