from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.algorithms import run_pgd
from mono.core.initialization import (
    least_squares_amplitudes,
    tls_esprit_single_snapshot,
)
from mono.core.io import save_bundle
from mono.core.metrics import crb_tau_rmse, matched_tau_error
from mono.core.sampling import draw_problem, noisy_measurement

from ._shared import profile_value


def generate(
    path: Path, *, profile: str = "these", safe: bool = True, force: bool = False
) -> Path:
    snrs = np.asarray(
        profile_value(profile, [20, 22, 23, 24, 25, 27, 30], [24, 30]), dtype=float
    )
    trials = int(profile_value(profile, 200, 2))
    iterations = int(profile_value(profile, 50, 3))
    config = {
        "figure": 1,
        "seed": 20250930,
        "snr_db": snrs.tolist(),
        "trials_per_snr": trials,
        "r": 5,
        "N": 65,
        "T": 65.0,
        "psf": "gaussian",
        "psf_sigma": 1.0,
        "minimum_separation": 2.0,
        "pgd_iterations": iterations,
        "profile": profile,
        "safeguard": safe,
        "diagonal_pseudoinverse": "exact",
    }
    rng_master = np.random.default_rng(config["seed"])
    tls_error = np.empty((snrs.size, trials))
    diag_error = np.empty_like(tls_error)
    crb = np.empty_like(tls_error)

    for i, snr in enumerate(snrs):
        for trial in range(trials):
            rng = np.random.default_rng(int(rng_master.integers(0, 10**9)))
            model, taus_true, amplitudes_true = draw_problem(
                count=5,
                N=65,
                T=65.0,
                psf="gaussian",
                psf_params={"sigma": 1.0},
                minimum_separation=2.0,
                rng=rng,
            )
            y, variance, _ = noisy_measurement(
                model, taus_true, amplitudes_true, float(snr), rng
            )
            taus_tls = tls_esprit_single_snapshot(
                y,
                5,
                65.0,
                g_hat=model.g_hat,
                equalization_floor=1e-6,
                covariance_subspace=True,
                forward_backward=True,
                rcond=1e-12,
                rotation_solver="solve",
            )
            amplitudes_tls = least_squares_amplitudes(model, y, taus_tls)
            refined = run_pgd(
                model,
                y,
                taus_tls,
                amplitudes_tls,
                preconditioner="diag",
                safe=safe,
                max_iter=iterations,
            )
            tls_error[i, trial] = matched_tau_error(taus_tls, taus_true, 65.0)
            diag_error[i, trial] = matched_tau_error(refined.taus, taus_true, 65.0)
            crb[i, trial] = crb_tau_rmse(model, taus_true, amplitudes_true, variance)

    return save_bundle(
        path,
        {
            "snr_db": snrs,
            "tls_rmse": tls_error,
            "diag_rmse": diag_error,
            "crb_rmse": crb,
        },
        config,
        force=force,
    )
