"""Matching, error metrics, and the delay Cramer-Rao bound."""

from __future__ import annotations

from itertools import permutations

import numpy as np
from numpy.typing import ArrayLike

from .model import FourierSpikeModel


def torus_difference(values: ArrayLike, T: float) -> np.ndarray:
    x = np.asarray(values)
    return (x + float(T) / 2.0) % float(T) - float(T) / 2.0


def minimum_separation(taus: ArrayLike, T: float) -> float:
    tau = np.asarray(taus, dtype=float).reshape(-1)
    if tau.size <= 1:
        return float(T)
    distances = np.abs(torus_difference(tau[:, None] - tau[None, :], T))
    np.fill_diagonal(distances, np.inf)
    return float(np.min(distances))


def matched_tau_error(
    estimate: ArrayLike,
    truth: ArrayLike,
    T: float,
    *,
    norm: str = "rmse",
) -> float:
    estimated = np.asarray(estimate, dtype=float).reshape(-1)
    target = np.asarray(truth, dtype=float).reshape(-1)
    if estimated.size != target.size or not np.all(np.isfinite(estimated)):
        return float(T) / 2.0
    best = np.inf
    for permutation in permutations(range(target.size)):
        differences = np.abs(torus_difference(estimated[list(permutation)] - target, T))
        value = (
            float(np.sqrt(np.mean(differences**2)))
            if norm == "rmse"
            else float(np.max(differences))
        )
        best = min(best, value)
    return float(best)


def s_error(
    amplitudes: ArrayLike,
    taus: ArrayLike,
    amplitudes_true: ArrayLike,
    taus_true: ArrayLike,
    *,
    T: float | None = None,
    amplitude_scale: float = 1.0,
    delay_scale: float = 1.0,
) -> float:
    amp = np.asarray(amplitudes).reshape(-1)
    tau = np.asarray(taus).reshape(-1)
    amp_true = np.asarray(amplitudes_true).reshape(-1)
    tau_true = np.asarray(taus_true).reshape(-1)
    delay_difference = tau - tau_true
    if T is not None:
        delay_difference = torus_difference(delay_difference, T)
    amp_part = float(amplitude_scale) * (amp - amp_true)
    tau_part = float(delay_scale) * np.abs(amp_true) * delay_difference
    return float(np.linalg.norm(np.concatenate([amp_part, tau_part])))


def crb_tau_rmse(
    model: FourierSpikeModel,
    taus: ArrayLike,
    amplitudes: ArrayLike,
    noise_variance: float,
) -> float:
    V = model.vandermonde(taus)
    GV = model.g_hat[:, None] * V
    GLV = (
        (model.lambda_diag * model.g_hat)[:, None]
        * V
        * np.asarray(amplitudes)[None, :]
    )
    jacobian = np.hstack([GV, 1.0j * GV, GLV])
    fisher = (2.0 / float(noise_variance)) * np.real(jacobian.conj().T @ jacobian)
    try:
        inverse = np.linalg.inv(fisher)
    except np.linalg.LinAlgError:
        inverse = np.linalg.pinv(fisher, hermitian=True)
    r = np.asarray(amplitudes).size
    diagonal = np.diag(inverse)[2 * r : 3 * r]
    return float(np.sqrt(np.mean(np.maximum(diagonal, 0.0))))
