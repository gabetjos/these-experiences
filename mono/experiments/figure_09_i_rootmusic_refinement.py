from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.algorithms import run_pgd
from mono.core.initialization import least_squares_amplitudes, root_music_single_snapshot
from mono.core.io import save_bundle
from mono.core.metrics import crb_tau_rmse, matched_tau_error
from mono.core.sampling import draw_problem, noisy_measurement

from ._shared import profile_value


METHODS = ("RootMUSIC", "Vanilla", "Full", "BlockDiag", "Diag")


def generate(path: Path, *, profile: str = "these", safe: bool = True, force: bool = False) -> Path:
    snrs = np.asarray(profile_value(profile, [20, 22, 23, 24, 25, 27, 30], [24, 30]), dtype=float)
    trials = int(profile_value(profile, 200, 2))
    iterations = int(profile_value(profile, 50, 3))
    values = np.empty((len(METHODS), snrs.size, trials))
    crb = np.empty((snrs.size, trials))
    rng_master = np.random.default_rng(20250930)

    for snr_index, snr in enumerate(snrs):
        for trial in range(trials):
            rng = np.random.default_rng(int(rng_master.integers(0, 10**9)))
            model, truth, amplitudes_true = draw_problem(
                count=5,
                N=65,
                T=65.0,
                psf="gaussian",
                psf_params={"sigma": 1.0},
                minimum_separation=2.0,
                rng=rng,
            )
            y, variance, _ = noisy_measurement(model, truth, amplitudes_true, float(snr), rng)
            tau0 = root_music_single_snapshot(y, 5, 65.0, g_hat=model.g_hat)
            amplitude0 = least_squares_amplitudes(model, y, tau0)
            values[0, snr_index, trial] = matched_tau_error(tau0, truth, 65.0)

            settings = (
                ("none", 0.001),
                ("full", 1.0),
                ("block", 1.0),
                ("diag", 1.0),
            )
            for method_index, (preconditioner, step_size) in enumerate(settings, start=1):
                result = run_pgd(
                    model,
                    y,
                    tau0,
                    amplitude0,
                    preconditioner=preconditioner,
                    safe=safe and preconditioner != "none",
                    max_iter=iterations,
                    step_size=step_size,
                )
                values[method_index, snr_index, trial] = matched_tau_error(
                    result.taus, truth, 65.0
                )
            crb[snr_index, trial] = crb_tau_rmse(model, truth, amplitudes_true, variance)

    metadata = {
        "figure": 9,
        "seed": 20250930,
        "snr_db": snrs.tolist(),
        "trials_per_snr": trials,
        "methods": list(METHODS),
        "r": 5,
        "N": 65,
        "T": 65.0,
        "gaussian_sigma": 1.0,
        "minimum_separation": 2.0,
        "pgd_iterations": iterations,
        "profile": profile,
        "safeguard": safe,
        "diagonal_pseudoinverse": "exact",
    }
    return save_bundle(
        path,
        {"snr_db": snrs, "tau_rmse": values, "crb_rmse": crb},
        metadata,
        force=force,
    )
