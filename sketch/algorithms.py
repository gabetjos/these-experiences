from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import find_peaks

from .data import make_rng
from .fourier import generate_signal_1d


def normalize_amplitudes(a: ArrayLike) -> np.ndarray:
    values = np.asarray(a, dtype=float)
    positive = np.maximum(values, 0.0)
    total = positive.sum()
    if total < 1e-30:
        return np.ones_like(positive) / len(positive)
    return positive / total


def em_known_sigma(
    X: ArrayLike,
    r: int,
    sigma: float,
    max_iter: int = 100,
    tol: float = 1e-4,
    rng: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    samples = np.asarray(X, dtype=float)
    generator = make_rng(rng)
    tau_hat = generator.choice(samples, size=int(r), replace=False)
    a_hat = np.ones(int(r), dtype=float) / int(r)

    for _ in range(int(max_iter)):
        weighted = []
        for k in range(int(r)):
            density = (1.0 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-0.5 * ((samples - tau_hat[k]) / sigma) ** 2)
            weighted.append(a_hat[k] * density)
        weighted = np.asarray(weighted).T
        responsibilities = weighted / (np.sum(weighted, axis=1, keepdims=True) + 1e-30)
        new_a = responsibilities.mean(axis=0)
        new_tau = np.array(
            [np.sum(responsibilities[:, k] * samples) / (np.sum(responsibilities[:, k]) + 1e-30) for k in range(int(r))]
        )
        delta = np.max(np.abs(new_tau - tau_hat)) + np.max(np.abs(new_a - a_hat))
        tau_hat, a_hat = new_tau, normalize_amplitudes(new_a)
        if delta < tol:
            break
    order = np.argsort(tau_hat)
    return a_hat[order], tau_hat[order]


def kmeans_known_sigma(
    X: ArrayLike,
    r: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    rng: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    samples = np.asarray(X, dtype=float)
    generator = make_rng(rng)
    tau_hat = generator.choice(samples, size=int(r), replace=False)
    labels = np.zeros(samples.shape[0], dtype=int)

    for _ in range(int(max_iter)):
        dists = np.abs(samples[:, None] - tau_hat[None, :])
        labels = np.argmin(dists, axis=1)
        new_tau = np.array(
            [samples[labels == k].mean() if np.any(labels == k) else tau_hat[k] for k in range(int(r))],
            dtype=float,
        )
        if np.max(np.abs(new_tau - tau_hat)) < tol:
            tau_hat = new_tau
            break
        tau_hat = new_tau

    a_hat = np.array([np.mean(labels == k) for k in range(int(r))], dtype=float)
    order = np.argsort(tau_hat)
    return normalize_amplitudes(a_hat[order]), tau_hat[order]


def omp_initialization_1d(
    y_noisy: ArrayLike,
    freqs: ArrayLike,
    g_hat: ArrayLike,
    r: int,
    tau_grid: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_noisy, dtype=np.complex128)
    f = np.asarray(freqs, dtype=float)
    g = np.asarray(g_hat, dtype=np.complex128)
    if tau_grid is None:
        tau_grid = np.linspace(-5, 5, 200, endpoint=False)
    grid = np.asarray(tau_grid, dtype=float)
    residual = y.copy()
    selected: list[float] = []
    a_hat_full = np.zeros(0, dtype=float)

    atoms_grid = g[:, None] * np.exp(-2j * np.pi * f[:, None] * grid[None, :])
    for _ in range(int(r)):
        scores = np.abs(np.sum(atoms_grid.conj() * residual[:, None], axis=0))
        selected.append(float(grid[int(np.argmax(scores))]))
        A = np.column_stack([g * np.exp(-2j * np.pi * f * tau) for tau in selected])
        A_real = np.vstack((A.real, A.imag))
        rhs = np.concatenate((y.real, y.imag))
        a_hat_full, _, _, _ = np.linalg.lstsq(A_real, rhs, rcond=None)
        residual = y - A @ a_hat_full

    order = np.argsort(selected)
    return np.asarray(a_hat_full)[order], np.asarray(selected, dtype=float)[order]


def pgd_refinement_1d(
    y_noisy: ArrayLike,
    freqs: ArrayLike,
    g_hat: ArrayLike,
    a_init: ArrayLike,
    tau_init: ArrayLike,
    max_iter: int = 500,
    step_a: float = 1.0,
    step_tau: float = 1.0,
    tol_update: float = 1e-8,
    tol_loss: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    y = np.asarray(y_noisy, dtype=np.complex128)
    f = np.asarray(freqs, dtype=float)
    g = np.asarray(g_hat, dtype=np.complex128)
    a_k = np.asarray(a_init, dtype=float).copy()
    tau_k = np.asarray(tau_init, dtype=float).copy()
    k0 = max(float(np.sum(np.abs(g) ** 2)), 1e-30)
    f_second = max(float(np.sum(np.abs(g) ** 2 * (2 * np.pi * f) ** 2)), 1e-30)
    losses: list[float] = []

    for _ in range(int(max_iter)):
        loss, grad_a, grad_tau = _pgd_refinement_loss_and_gradient_1d(y, f, g, a_k, tau_k)
        losses.append(loss)

        a_safe = np.maximum(np.abs(a_k), 1e-8)
        delta_a = -step_a * (1 / k0) * grad_a
        delta_tau = -step_tau * (1 / f_second) * (a_safe**-2) * grad_tau
        if not np.all(np.isfinite(delta_a)) or not np.all(np.isfinite(delta_tau)):
            break
        a_k += delta_a
        tau_k += delta_tau
        update_norm = float(np.max(np.abs(np.concatenate((delta_a, delta_tau)))))
        new_loss, _, _ = _pgd_refinement_loss_and_gradient_1d(y, f, g, a_k, tau_k)
        if not np.isfinite(new_loss):
            break
        loss_scale = max(abs(loss), abs(new_loss), np.finfo(float).tiny)
        relative_loss_change = abs(loss - new_loss) / loss_scale
        if update_norm <= float(tol_update) or relative_loss_change <= float(tol_loss):
            losses.append(new_loss)
            break
    else:
        final_loss, _, _ = _pgd_refinement_loss_and_gradient_1d(y, f, g, a_k, tau_k)
        losses.append(final_loss)

    order = np.argsort(tau_k)
    return a_k[order], tau_k[order], losses


def _pgd_refinement_loss_and_gradient_1d(
    y: ArrayLike,
    freqs: ArrayLike,
    g_hat: ArrayLike,
    a: ArrayLike,
    tau: ArrayLike,
) -> tuple[float, np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=np.complex128)
    f = np.asarray(freqs, dtype=float)
    g = np.asarray(g_hat, dtype=np.complex128)
    a_arr = np.asarray(a, dtype=float)
    tau_arr = np.asarray(tau, dtype=float)
    y_model = generate_signal_1d(a_arr, tau_arr, f, g, sign=-1)
    error = y_model - y_arr
    loss = float(0.5 * np.linalg.norm(error) ** 2)
    grad_a = np.zeros_like(a_arr)
    grad_tau = np.zeros_like(tau_arr)
    for j in range(len(a_arr)):
        atom = g * np.exp(-2j * np.pi * f * tau_arr[j])
        grad_a[j] = np.real(np.vdot(atom, error))
        d_atom = -2j * np.pi * f * atom
        grad_tau[j] = np.real(np.vdot(d_atom, error) * a_arr[j])
    return loss, grad_a, grad_tau


def g_hat_gauss(freqs: ArrayLike, sigma: float = 1.0) -> np.ndarray:
    f = np.asarray(freqs, dtype=float)
    return np.exp(-2 * (np.pi * f * sigma) ** 2)
