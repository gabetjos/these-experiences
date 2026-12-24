"""Single-snapshot spectral initializers and amplitude least squares."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .model import FourierSpikeModel


def hankel_matrix(samples: ArrayLike, rows: int | None = None) -> NDArray[np.complex128]:
    x = np.asarray(samples, dtype=np.complex128).reshape(-1)
    rows = x.size // 2 if rows is None else int(rows)
    columns = x.size - rows + 1
    if rows <= 0 or columns <= 0:
        raise ValueError("Invalid Hankel dimensions.")
    return np.asarray([x[i : i + columns] for i in range(rows)])


def equalize(samples: ArrayLike, g_hat: ArrayLike, floor: float) -> NDArray[np.complex128]:
    y = np.asarray(samples, dtype=np.complex128).reshape(-1)
    g = np.asarray(g_hat, dtype=np.complex128).reshape(-1)
    weights = np.where(np.abs(g) > floor, 1.0 / g, np.conj(g) / (np.abs(g) ** 2 + floor))
    return weights * y


def least_squares_amplitudes(
    model: FourierSpikeModel,
    y: ArrayLike,
    taus: ArrayLike,
    *,
    rcond: float | None = None,
) -> NDArray[np.complex128]:
    design = model.g_hat[:, None] * model.vandermonde(taus)
    if rcond is None:
        return np.linalg.lstsq(design, np.asarray(y), rcond=None)[0]
    return np.linalg.pinv(design, rcond=rcond) @ np.asarray(y)


def tls_esprit_single_snapshot(
    y: ArrayLike,
    rank: int,
    T: float,
    *,
    g_hat: ArrayLike | None = None,
    equalization_floor: float = 1e-10,
    rows: int | None = None,
    covariance_subspace: bool = True,
    forward_backward: bool = True,
    rcond: float = 1e-10,
    rotation_solver: str = "pinv",
) -> NDArray[np.float64]:
    """TLS-ESPRIT with configurable, shared subspace extraction.

    The covariance/forward-backward settings reproduce Figure 1. Direct
    Hankel-SVD settings reproduce the initializer used by Figures 8 and 9.
    """
    samples = np.asarray(y, dtype=np.complex128).reshape(-1)
    if g_hat is not None:
        samples = equalize(samples, g_hat, equalization_floor)
    if rows is None:
        rows = max(samples.size // 2, rank + 1) if covariance_subspace else samples.size // 2 + 1
    H = hankel_matrix(samples, rows=rows)

    if covariance_subspace:
        covariance = H @ H.conj().T
        if forward_backward:
            exchange = np.fliplr(np.eye(rows))
            covariance = 0.5 * (covariance + exchange @ covariance.conj() @ exchange)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        signal = eigenvectors[:, np.argsort(eigenvalues)[::-1][:rank]]
    else:
        signal = np.linalg.svd(H, full_matrices=False)[0][:, :rank]

    upper = signal[:-1, :]
    lower = signal[1:, :]
    stacked = np.hstack([upper, lower])
    V = np.linalg.svd(stacked, full_matrices=False)[2].conj().T
    smallest = V[:, -rank:]
    V1, V2 = smallest[:rank, :], smallest[rank:, :]
    if rotation_solver == "solve":
        try:
            rotation = -np.linalg.solve(V2.T, V1.T).T
        except np.linalg.LinAlgError:
            rotation = -V1 @ np.linalg.pinv(V2, rcond=rcond)
    elif rotation_solver == "pinv":
        rotation = -V1 @ np.linalg.pinv(V2, rcond=rcond)
    else:
        raise ValueError("rotation_solver must be 'solve' or 'pinv'")
    nodes = np.linalg.eigvals(rotation)
    taus = (-float(T) * np.angle(nodes) / (2.0 * np.pi)) % float(T)
    return np.sort(np.real(taus))


def root_music_single_snapshot(
    y: ArrayLike,
    rank: int,
    T: float,
    *,
    g_hat: ArrayLike | None = None,
    equalization_floor: float = 1e-6,
    forward_backward: bool = True,
) -> NDArray[np.float64]:
    samples = np.asarray(y, dtype=np.complex128).reshape(-1)
    if g_hat is not None:
        samples = equalize(samples, g_hat, equalization_floor)
    rows = max(samples.size // 2, rank + 1)
    H = hankel_matrix(samples, rows)
    covariance = H @ H.conj().T
    if forward_backward:
        exchange = np.fliplr(np.eye(rows))
        covariance = 0.5 * (covariance + exchange @ covariance.conj() @ exchange)
    values, vectors = np.linalg.eigh(covariance)
    noise = vectors[:, np.argsort(values)[::-1]][:, rank:]
    projector = noise @ noise.conj().T
    coefficients = np.asarray(
        [np.sum(np.diag(projector, k=k)) for k in range(-(rows - 1), rows)],
        dtype=np.complex128,
    )
    roots = np.roots(coefficients)
    inside = roots[np.abs(roots) < 1.0]
    if inside.size < rank:
        chosen = roots[np.argsort(np.abs(np.abs(roots) - 1.0))[:rank]]
    else:
        chosen = inside[np.argsort(1.0 - np.abs(inside))[:rank]]
    angles = np.sort(np.angle(chosen) % (2.0 * np.pi))
    return angles * float(T) / (2.0 * np.pi)
