from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.algorithms import run_pgd
from mono.core.initialization import least_squares_amplitudes
from mono.core.io import save_bundle
from mono.core.metrics import s_error
from mono.core.sampling import draw_problem, sample_amplitudes

from ._shared import profile_value


METHODS = ("Vanilla", "Full", "BlockDiag", "Diag")


def generate(path: Path, *, profile: str = "these", safe: bool = False, force: bool = False) -> Path:
    dynamic_ranges = np.asarray([1.0, 10.0, 100.0, 1000.0])
    trials = int(profile_value(profile, 500, 2))
    iterations = int(profile_value(profile, 50, 3))
    traces = np.empty((4, 4, trials, iterations))
    rng_master = np.random.default_rng(20250930)

    for range_index, dynamic_range in enumerate(dynamic_ranges):
        for trial in range(trials):
            rng = np.random.default_rng(int(rng_master.integers(0, 10**9)))
            model, truth, _ = draw_problem(
                count=5,
                N=65,
                T=65.0,
                psf="gaussian",
                psf_params={"sigma": 1.0},
                minimum_separation=2.0,
                rng=rng,
            )
            amplitudes_true = sample_amplitudes(5, rng, dynamic_range=float(dynamic_range))
            y = model.forward(truth, amplitudes_true)
            tau0 = (truth + rng.uniform(-1.0, 1.0, size=5) * 0.1) % 65.0
            amplitude0 = least_squares_amplitudes(model, y, tau0)
            settings = (
                ("none", 1e-7, 1e-12),
                ("full", 1.0, 1e-12),
                ("block", 1.0, 1e-12),
                ("diag", 1.0, 1e-16),
            )
            for method_index, (preconditioner, step, rcond) in enumerate(settings):
                result = run_pgd(
                    model,
                    y,
                    tau0,
                    amplitude0,
                    preconditioner=preconditioner,
                    safe=safe and preconditioner != "none",
                    max_iter=iterations,
                    step_size=step,
                    solver="solve",
                    rcond=rcond,
                )
                traces[method_index, range_index, trial] = [
                    s_error(amp, tau, amplitudes_true, truth)
                    for amp, tau in zip(result.amplitude_history, result.tau_history)
                ]

    metadata = {
        "figure": 13,
        "seed": 20250930,
        "methods": list(METHODS),
        "dynamic_ranges": dynamic_ranges.tolist(),
        "r": 5,
        "N": 65,
        "T": 65.0,
        "gaussian_sigma": 1.0,
        "minimum_separation": 2.0,
        "trials": trials,
        "iterations": iterations,
        "initial_tau_offset": 0.1,
        "vanilla_step_size": 1e-7,
        "profile": profile,
        "safeguard": safe,
    }
    return save_bundle(
        path,
        {"dynamic_ranges": dynamic_ranges, "s_error": traces},
        metadata,
        force=force,
    )
