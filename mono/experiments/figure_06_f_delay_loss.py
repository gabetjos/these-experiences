from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.io import save_bundle
from mono.core.model import FourierSpikeModel

from ._shared import connected_components, profile_value


def generate(path: Path, *, profile: str = "these", force: bool = False) -> Path:
    N_values = np.asarray([5, 7, 13, 21, 41, 201], dtype=int)
    grid_size = int(profile_value(profile, 101, 21))
    T = 65.0
    d_values = np.linspace(-10.0, 10.0, grid_size)
    truth = np.asarray([0.25 * T, 0.25 * T + 10.0])
    amplitudes = np.ones(2, dtype=np.complex128)
    losses = np.empty((N_values.size, grid_size, grid_size))
    convex = np.empty_like(losses, dtype=bool)
    minima = np.zeros_like(losses, dtype=bool)

    for n_index, N in enumerate(N_values):
        model = FourierSpikeModel(
            N=int(N), T=T, psf="gaussian", psf_params={"sigma": 1.0}
        )
        y = model.forward(truth, amplitudes)
        for row, d1 in enumerate(d_values):
            for column, d0 in enumerate(d_values):
                taus = (truth + np.asarray([d0, d1])) % T
                residual = y - model.forward(taus, amplitudes)
                losses[n_index, row, column] = 0.5 * np.vdot(residual, residual).real
                hessian = np.real(model.hessian(y, taus, amplitudes))[2:, 2:]
                hessian = 0.5 * (hessian + hessian.T)
                convex[n_index, row, column] = np.min(np.linalg.eigvalsh(hessian)) > -1e-12

        labels, component_count = connected_components(convex[n_index])
        for component in range(1, component_count + 1):
            restricted = np.where(labels == component, losses[n_index], np.inf)
            minima[n_index][np.unravel_index(np.argmin(restricted), restricted.shape)] = True

    metadata = {
        "figure": 6,
        "N_values": N_values.tolist(),
        "T": T,
        "r": 2,
        "gaussian_sigma": 1.0,
        "minimum_separation": 10.0,
        "grid_size": grid_size,
        "profile": profile,
    }
    return save_bundle(
        path,
        {
            "N_values": N_values,
            "d_values": d_values,
            "loss": losses,
            "convex_mask": convex.astype(np.uint8),
            "minima_mask": minima.astype(np.uint8),
        },
        metadata,
        force=force,
    )
