from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from sketch.algorithms import (
    em_known_sigma,
    g_hat_gauss,
    kmeans_known_sigma,
    normalize_amplitudes,
    omp_initialization_1d,
    pgd_refinement_1d,
)
from sketch.data import (
    kl_divergence_gauss_hermite,
    kl_divergence_monte_carlo,
    kl_divergence_quadrature,
    make_rng,
    sample_from_distribution,
)
from sketch.fourier import empirical_characteristic_function
from sketch.io import read_csv, write_csv
from sketch.plotting import copy_as_figure, save_runtime_plot


FIELDS = [
    "n",
    "repeats",
    "kl_em",
    "kl_kmeans",
    "kl_omp",
    "kl_omp_pgd",
    "time_em",
    "time_kmeans",
    "time_omp",
    "time_omp_pgd",
]


def _positive_kl(value: float) -> float:
    return max(float(value), 1e-12)


def _kl_divergence(config: dict, a_p: np.ndarray, tau_p: np.ndarray, a_q: np.ndarray, tau_q: np.ndarray, sigma: float, rng: np.random.Generator) -> float:
    method = str(config.get("kl_method", "gauss_hermite")).lower()
    if method in {"gauss_hermite", "hermite", "gh", "quadrature", "deterministic"}:
        return kl_divergence_gauss_hermite(
            a_p,
            tau_p,
            a_q,
            tau_q,
            sigma,
            n_points=int(config.get("kl_gh_points", config.get("kl_quadrature_points", 80))),
        )
    if method in {"legendre", "legendre_quadrature"}:
        bounds = None
        if "kl_quadrature_bounds" in config:
            raw_bounds = config["kl_quadrature_bounds"]
            bounds = (float(raw_bounds[0]), float(raw_bounds[1]))
        return kl_divergence_quadrature(
            a_p,
            tau_p,
            a_q,
            tau_q,
            sigma,
            n_quad=int(config.get("kl_quadrature_points", 2048)),
            bounds=bounds,
            tail_sigma=float(config.get("kl_quadrature_tail_sigma", 10.0)),
        )
    if method in {"monte_carlo", "mc"}:
        return kl_divergence_monte_carlo(a_p, tau_p, a_q, tau_q, sigma, int(config["kl_mc"]), rng=rng)
    raise ValueError(f"Unsupported runtime KL method: {method}")


def run(config: dict, output_dir: str | Path, seed: int) -> dict[str, Path]:
    output = Path(output_dir)
    rng = make_rng(seed)
    r = int(config["r"])
    sigma = float(config["sigma_known"])
    alpha_true = np.asarray(config["alpha_true"], dtype=float)
    tau_true = np.asarray(config["tau_true"], dtype=float)
    freqs = np.linspace(float(config["freq_min"]), float(config["freq_max"]), int(config["freqs_count"]))
    g_hat = g_hat_gauss(freqs, sigma=sigma)
    tau_grid = np.linspace(float(config["omp_grid_min"]), float(config["omp_grid_max"]), int(config["omp_grid_size"]), endpoint=False)

    rows: list[dict[str, float]] = []
    n_to_repeats = {int(k): int(v) for k, v in config["n_samples_to_repeats"].items()}
    for n, repeats in sorted(n_to_repeats.items()):
        kl_em_vals: list[float] = []
        kl_km_vals: list[float] = []
        kl_omp_vals: list[float] = []
        kl_pgd_vals: list[float] = []
        t_em_vals: list[float] = []
        t_km_vals: list[float] = []
        t_omp_vals: list[float] = []
        t_pgd_vals: list[float] = []

        for _ in range(repeats):
            child_seed = int(rng.integers(0, 2**32 - 1))
            child = make_rng(child_seed)
            X = sample_from_distribution(alpha_true, tau_true, n, sigma, rng=child)

            t0 = time.perf_counter()
            a_em, tau_em = em_known_sigma(X, r, sigma, max_iter=int(config["em_max_iter"]), tol=float(config["tol"]), rng=child)
            t_em_vals.append(time.perf_counter() - t0)
            kl_em_vals.append(_kl_divergence(config, alpha_true, tau_true, a_em, tau_em, sigma, child))

            t0 = time.perf_counter()
            a_km, tau_km = kmeans_known_sigma(X, r, max_iter=int(config["kmeans_max_iter"]), tol=float(config["tol"]), rng=child)
            t_km_vals.append(time.perf_counter() - t0)
            kl_km_vals.append(_kl_divergence(config, alpha_true, tau_true, a_km, tau_km, sigma, child))

            t0 = time.perf_counter()
            y_noisy = empirical_characteristic_function(X, freqs)
            a_omp, tau_omp = omp_initialization_1d(y_noisy, freqs, g_hat, r, tau_grid=tau_grid)
            dt_omp = time.perf_counter() - t0
            t_omp_vals.append(dt_omp)
            kl_omp_vals.append(_kl_divergence(config, alpha_true, tau_true, normalize_amplitudes(a_omp), tau_omp, sigma, child))

            t0 = time.perf_counter()
            a_pgd, tau_pgd, _ = pgd_refinement_1d(
                y_noisy,
                freqs,
                g_hat,
                a_omp,
                tau_omp,
                max_iter=int(config["pgd_max_iter"]),
                step_a=float(config["pgd_step_a"]),
                step_tau=float(config["pgd_step_tau"]),
                tol_update=float(config["pgd_tol_update"]),
                tol_loss=float(config["pgd_tol_loss"]),
            )
            t_pgd_vals.append((time.perf_counter() - t0) + dt_omp)
            kl_pgd_vals.append(_kl_divergence(config, alpha_true, tau_true, normalize_amplitudes(a_pgd), tau_pgd, sigma, child))

        rows.append(
            {
                "n": n,
                "repeats": repeats,
                "kl_em": _positive_kl(np.mean(kl_em_vals)),
                "kl_kmeans": _positive_kl(np.mean(kl_km_vals)),
                "kl_omp": _positive_kl(np.mean(kl_omp_vals)),
                "kl_omp_pgd": _positive_kl(np.mean(kl_pgd_vals)),
                "time_em": float(np.mean(t_em_vals)),
                "time_kmeans": float(np.mean(t_km_vals)),
                "time_omp": float(np.mean(t_omp_vals)),
                "time_omp_pgd": float(np.mean(t_pgd_vals)),
            }
        )

    metrics = write_csv(output / "metrics.csv", rows, fieldnames=FIELDS)
    figure = save_runtime_plot(rows, output / "runtime.pdf")
    copy_as_figure(figure)
    return {"metrics": metrics, "figure": figure}


def plot(input_dir: str | Path) -> Path:
    base = Path(input_dir)
    rows = [{key: float(value) for key, value in row.items()} for row in read_csv(base / "metrics.csv")]
    figure = save_runtime_plot(rows, base / "runtime.pdf")
    copy_as_figure(figure)
    return figure
