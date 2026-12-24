from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.algorithms import pgd_step
from mono.core.safe import initial_margin
from mono.core.initialization import least_squares_amplitudes
from mono.core.io import save_bundle
from mono.core.metrics import matched_tau_error, minimum_separation, s_error
from mono.core.sampling import draw_problem, sample_amplitudes

from ._shared import profile_value


METHODS = ("Full", "BlockDiag", "Diag")
PRECONDITIONERS = ("full", "block", "diag")


def _converges(model, y, tau0, amplitude0, truth, amplitudes_true, preconditioner, max_iter, safe):
    margin = initial_margin(tau0, model.T, model.band_rho) if safe else 0.0
    tau, amplitude = tau0.copy(), amplitude0.copy()
    for _ in range(max_iter):
        error = s_error(amplitude, tau, amplitudes_true, truth)
        if error < 1e-3:
            return True
        if error > 10.0:
            return False
        tau, amplitude = pgd_step(
            model,
            y,
            tau,
            amplitude,
            preconditioner=preconditioner,
            safe_margin=margin,
            solver="solve",
            rcond=1e-16 if preconditioner == "diag" else 1e-12,
        )
        tau %= model.T
    return s_error(amplitude, tau, amplitudes_true, truth) < 1e-3


def _radius(model, y, truth, amplitudes_true, preconditioner, n_steps, max_iter, safe):
    direction = np.asarray([1.0, -1.0]) / np.sqrt(2.0)
    separation = minimum_separation(truth, model.T)
    offsets = np.linspace(0.0, 0.9 * separation / 2.0, n_steps + 1)
    last_good = 0.0
    for offset in offsets:
        tau0 = (truth + offset * direction) % model.T
        amplitude0 = least_squares_amplitudes(model, y, tau0)
        if not _converges(
            model, y, tau0, amplitude0, truth, amplitudes_true, preconditioner, max_iter, safe
        ):
            break
        last_good = matched_tau_error(tau0, truth, model.T)
    return last_good


def generate(path: Path, *, profile: str = "these", safe: bool = False, paired: bool = False, force: bool = False) -> Path:
    N_values = np.asarray(profile_value(profile, [5, 13, 21, 27, 41, 53, 63], [5, 63]), dtype=int)
    experiments = 3 if paired else int(profile_value(profile, 20, 1))
    n_steps = 20 if paired else int(profile_value(profile, 200, 5))
    max_iter = 80 if paired else int(profile_value(profile, 250, 5))
    radii = np.empty((3, experiments, N_values.size))
    rng = np.random.default_rng(5467)

    for experiment in range(experiments):
        for n_index, N in enumerate(N_values):
            model, truth, _ = draw_problem(
                count=2,
                N=int(N),
                T=65.0,
                psf="gaussian",
                psf_params={"sigma": 0.1},
                minimum_separation=10.0,
                rng=rng,
            )
            amplitudes_true = sample_amplitudes(2, rng, dynamic_range=6.0)
            y = model.forward(truth, amplitudes_true)
            for method_index, preconditioner in enumerate(PRECONDITIONERS):
                radii[method_index, experiment, n_index] = _radius(
                    model, y, truth, amplitudes_true, preconditioner, n_steps, max_iter, safe
                )

    metadata = {
        "figure": 15,
        "seed": 5467,
        "methods": list(METHODS),
        "N_values": N_values.tolist(),
        "T": 65.0,
        "r": 2,
        "gaussian_sigma": 0.1,
        "minimum_separation": 10.0,
        "dynamic_range": 6.0,
        "experiments": experiments,
        "line_search_steps": n_steps,
        "maximum_pgd_iterations": max_iter,
        "convergence_threshold": 1e-3,
        "profile": profile,
        "safeguard": safe,
    }
    return save_bundle(
        path,
        {"N_values": N_values, "basin_radius": radii},
        metadata,
        force=force,
    )
