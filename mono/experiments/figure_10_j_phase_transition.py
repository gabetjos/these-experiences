from __future__ import annotations

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np

from mono.core.algorithms import run_pgd, run_variable_projection
from mono.core.initialization import least_squares_amplitudes, tls_esprit_single_snapshot
from mono.core.io import save_bundle
from mono.core.metrics import matched_tau_error
from mono.core.model import FourierSpikeModel
from mono.core.sampling import complex_normal, sample_amplitudes, sample_spikes_with_exact_minimum_separation
from mono.core.spectral import continuous_gaussian_constants

from ._shared import profile_value


METHOD_KEYS = (
    "tls_esprit",
    "tls_vanilla_gd",
    "tls_varpro",
    "tls_pgd_full",
    "tls_pgd_block",
    "tls_pgd_diag",
)

METHOD_LABELS = (
    "TLS-ESPRIT",
    "TLS-ESPRIT + Vanilla GD\n100 iter, lr=$1e-3/N$",
    "TLS-ESPRIT + VarPro\n100 iter, lr=$1/N$, no precond.",
    "TLS-ESPRIT + Full PGD\n100 iter, lr=1",
    "TLS-ESPRIT + BlockDiag PGD\n100 iter, lr=1",
    "TLS-ESPRIT + Diag PGD\n100 iter, lr=1",
)


def _evaluate_trial(task):
    model, truth, y, rank, T, N, iterations, safe, delta_index, snr_index, trial = task
    tau_md = np.full(len(METHOD_KEYS), T / 2.0)
    tau_rmse = np.full(len(METHOD_KEYS), T / 2.0)
    outputs: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(METHOD_KEYS)
    try:
        tau_tls = tls_esprit_single_snapshot(
            y,
            rank,
            T,
            g_hat=model.g_hat,
            equalization_floor=1e-10,
            covariance_subspace=False,
            forward_backward=False,
            rows=N // 2 + 1,
            rcond=1e-10,
        )
        amplitude_tls = least_squares_amplitudes(
            model, y, tau_tls, rcond=1e-10
        )
        outputs[0] = (tau_tls, amplitude_tls)
        vanilla = run_pgd(
            model,
            y,
            tau_tls,
            amplitude_tls,
            preconditioner="none",
            max_iter=iterations,
            step_size=1e-3,
            loss_scale=1.0 / N,
            wrap_period=T,
        )
        outputs[1] = (vanilla.taus, vanilla.amplitudes)
        tau_varpro, amplitude_varpro = run_variable_projection(
            model,
            y,
            tau_tls,
            max_iter=iterations,
            step_size=1.0,
            loss_scale=1.0 / N,
            rcond=1e-10,
            wrap_period=T,
        )
        outputs[2] = (tau_varpro, amplitude_varpro)
        for method_index, preconditioner in enumerate(("full", "block", "diag"), start=3):
            result = run_pgd(
                model,
                y,
                tau_tls,
                amplitude_tls,
                preconditioner=preconditioner,
                safe=safe,
                max_iter=iterations,
                loss_scale=1.0 / N,
                solver="pinv",
                rcond=1e-10,
                wrap_period=T,
            )
            outputs[method_index] = (result.taus, result.amplitudes)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        pass

    for method_index, output in enumerate(outputs):
        if output is None:
            continue
        estimate = output[0]
        tau_md[method_index] = matched_tau_error(
            estimate, truth, T, norm="max"
        )
        tau_rmse[method_index] = matched_tau_error(
            estimate, truth, T, norm="rmse"
        )

    return delta_index, snr_index, trial, tau_md, tau_rmse


def generate(path: Path, *, profile: str = "these", safe: bool = False, paired: bool = False, bandlimited_grid: bool = False, force: bool = False) -> Path:
    seed = 2026
    rank = 5
    sigma = 1.0
    delta_rho = np.asarray(
        profile_value(profile, [0.04, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.45, 3.50], [0.10, 0.45]),
        dtype=float,
    )
    snrs = np.asarray(
        profile_value(profile, [13.5, 15.0, 16.5, 19.0, 22.0, 25.0, 30.0], [19.0, 30.0]),
        dtype=float,
    )
    trials = (8 if paired else int(profile_value(profile, 100, 1)))
    iterations = (35 if paired else int(profile_value(profile, 100, 2)))
    spectral_grid = int(profile_value(profile, 120_001, 20_001))
    energy, rho_values, rho = continuous_gaussian_constants(
        sigma, fmax=40.0, grid_size=spectral_grid
    )
    if safe or paired or bandlimited_grid:
        from mono.core.spectral import band_constants
        energy, rho_values, rho = band_constants(1.0, sigma)
    separations = delta_rho * rho
    T = max(65.0, 1.40 * rank * float(np.max(separations)))
    N = int(np.ceil(T))
    if N % 2 == 0:
        N += 1
    if safe or paired or bandlimited_grid:
        T = N = 257
    model = FourierSpikeModel(N=N, T=T, psf="gaussian", psf_params={"sigma": sigma})
    rng = np.random.default_rng(seed)
    shape = (len(METHOD_KEYS), snrs.size, delta_rho.size, trials)
    tau_md = np.full(shape, T / 2.0)
    tau_rmse = np.full(shape, T / 2.0)

    tasks = []
    for delta_index, separation in enumerate(separations):
        for snr_index, snr in enumerate(snrs):
            for trial in range(trials):
                truth = sample_spikes_with_exact_minimum_separation(
                    rank, T, float(separation), rng
                )
                amplitudes_true = sample_amplitudes(rank, rng, unit_modulus=True)
                clean = model.forward(truth, amplitudes_true)
                signal_power = np.linalg.norm(clean) ** 2 / N
                variance = signal_power * 10.0 ** (-float(snr) / 10.0)
                y = clean + complex_normal(clean.shape, variance, rng)
                tasks.append((model, truth, y, rank, T, N, iterations, safe, delta_index, snr_index, trial))

    workers = int(os.environ.get("SINGLE_SNAPSHOT_WORKERS", "1"))
    if workers < 1:
        raise ValueError("SINGLE_SNAPSHOT_WORKERS must be positive")
    if workers == 1:
        outputs = map(_evaluate_trial, tasks)
        for di, si, ti, md, rmse in outputs:
            tau_md[:, si, di, ti] = md
            tau_rmse[:, si, di, ti] = rmse
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for di, si, ti, md, rmse in executor.map(_evaluate_trial, tasks, chunksize=8):
                tau_md[:, si, di, ti] = md
                tau_rmse[:, si, di, ti] = rmse

    metadata = {
        "figures": [10, 11],
        "seed": seed,
        "r": rank,
        "N": N,
        "T": T,
        "B_effective": N / T,
        "gaussian_sigma": sigma,
        "delta_rho_values": delta_rho.tolist(),
        "snr_db_values": snrs.tolist(),
        "trials_per_pixel": trials,
        "refinement_iterations": iterations,
        "method_keys": list(METHOD_KEYS),
        "method_labels": list(METHOD_LABELS),
        "rho": rho,
        "rho_values": rho_values.tolist(),
        "spectral_energy": energy.tolist(),
        "profile": profile,
        "safeguard": safe,
    }
    return save_bundle(
        path,
        {
            "snr_db": snrs,
            "delta_rho": delta_rho,
            "separations": separations,
            "tau_md": tau_md,
            "tau_rmse": tau_rmse,
            "rho": np.asarray(rho),
        },
        metadata,
        force=force,
    )
