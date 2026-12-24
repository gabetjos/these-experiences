from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.algorithms import run_pgd
from mono.core.initialization import least_squares_amplitudes
from mono.core.io import save_bundle
from mono.core.metrics import minimum_separation, s_error
from mono.core.sampling import draw_problem, noisy_measurement, sample_amplitudes

from ._shared import profile_value, sample_far_locations


METHODS = ("Full", "BlockDiag", "Diag")
PRECONDITIONERS = ("full", "block", "diag")


def generate(path: Path, *, profile: str = "these", safe: bool = False, force: bool = False) -> Path:
    false_counts = np.asarray([1, 3, 6], dtype=int)
    trials = int(profile_value(profile, 50, 2))
    iterations = int(profile_value(profile, 10, 3))
    traces = np.empty((false_counts.size, 3, trials, iterations))

    for false_index, false_count in enumerate(false_counts):
        rng_master = np.random.default_rng(20250930)
        for trial in range(trials):
            rng = np.random.default_rng(int(rng_master.integers(0, 10**9)))
            model, truth, _ = draw_problem(
                count=3,
                N=129,
                T=65.0,
                psf="gaussian",
                psf_params={"sigma": 1.0},
                minimum_separation=6.0,
                rng=rng,
            )
            amplitudes_true = sample_amplitudes(3, rng, dynamic_range=3.0)
            y, _, _ = noisy_measurement(model, truth, amplitudes_true, 60.0, rng)
            tau_near = (truth + rng.uniform(-1.0, 1.0, size=3) * 0.1) % 65.0
            separation = minimum_separation(truth, 65.0)
            extras = sample_far_locations(
                rng,
                int(false_count),
                truth,
                65.0,
                separation,
                separation,
            )
            tau0 = np.concatenate([tau_near, extras])
            amplitude0 = least_squares_amplitudes(model, y, tau0)
            amplitude0[-false_count:] *= 0.1
            target_tau = np.concatenate([truth, extras])
            target_amplitude = np.concatenate(
                [amplitudes_true, np.zeros(false_count, dtype=np.complex128)]
            )
            for method_index, preconditioner in enumerate(PRECONDITIONERS):
                result = run_pgd(
                    model,
                    y,
                    tau0,
                    amplitude0,
                    preconditioner=preconditioner,
                    safe=safe and preconditioner != "none",
                    max_iter=iterations,
                    solver="solve",
                    rcond=1e-16 if preconditioner == "diag" else 1e-12,
                )
                traces[false_index, method_index, trial] = [
                    s_error(amp, tau, target_amplitude, target_tau)
                    for amp, tau in zip(result.amplitude_history, result.tau_history)
                ]

    metadata = {
        "figure": 14,
        "seed": 20250930,
        "methods": list(METHODS),
        "false_spike_counts": false_counts.tolist(),
        "r_true": 3,
        "N": 129,
        "T": 65.0,
        "gaussian_sigma": 1.0,
        "minimum_separation": 6.0,
        "snr_db": 60.0,
        "trials": trials,
        "iterations": iterations,
        "initial_tau_offset": 0.1,
        "false_amplitude_shrinkage": 0.1,
        "profile": profile,
        "safeguard": safe,
    }
    return save_bundle(
        path,
        {"false_spike_counts": false_counts, "s_error": traces},
        metadata,
        force=force,
    )
