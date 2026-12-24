from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.io import save_bundle
from mono.core.model import FourierSpikeModel
from mono.core.sampling import draw_problem

from ._shared import profile_value


def _projection_errors(hessian: np.ndarray, rank: int) -> tuple[float, float]:
    block = np.zeros_like(hessian)
    block[:rank, :rank] = hessian[:rank, :rank]
    block[rank:, rank:] = hessian[rank:, rank:]
    diagonal = np.diag(np.diag(hessian))
    denominator = np.linalg.norm(hessian, "fro") ** 2 + 1e-16
    return (
        float(max(np.linalg.norm(hessian - block, "fro") ** 2 / denominator, 1e-18)),
        float(max(np.linalg.norm(hessian - diagonal, "fro") ** 2 / denominator, 1e-18)),
    )


def generate(path: Path, *, profile: str = "these", force: bool = False) -> Path:
    N_values = np.asarray(
        profile_value(profile, [17, 25, 33, 41, 49, 57, 65, 81, 97, 113, 129], [17, 65, 129]),
        dtype=int,
    )
    sigmas = np.asarray([1.0, 0.75, 0.5])
    trials = int(profile_value(profile, 100, 3))
    config = {
        "figure": 2,
        "seed": 20250930,
        "N_values": N_values.tolist(),
        "T": 65.0,
        "r": 7,
        "minimum_separation": 3.0,
        "gaussian_sigmas": sigmas.tolist(),
        "trials": trials,
        "plotted_sigma": 0.5,
        "plotted_structures": ["amp/t block-diag", "diag"],
        "profile": profile,
    }
    rng = np.random.default_rng(config["seed"])
    truths = []
    for _ in range(trials):
        _, taus, amplitudes = draw_problem(
            count=7,
            N=int(np.max(N_values)),
            T=65.0,
            psf="identity",
            psf_params=None,
            minimum_separation=3.0,
            rng=rng,
        )
        truths.append((taus, amplitudes))

    raw = np.empty((sigmas.size, N_values.size, trials, 2))
    for sigma_index, sigma in enumerate(sigmas):
        for n_index, N in enumerate(N_values):
            model = FourierSpikeModel(
                N=int(N), T=65.0, psf="gaussian", psf_params={"sigma": float(sigma)}
            )
            for trial, (taus, amplitudes) in enumerate(truths):
                raw[sigma_index, n_index, trial] = _projection_errors(
                    model.gauss_newton_hessian(taus, amplitudes), 7
                )

    return save_bundle(
        path,
        {
            "N_values": N_values,
            "B_values": N_values / 65.0,
            "sigmas": sigmas,
            "relative_errors": raw,
        },
        config,
        force=force,
    )
