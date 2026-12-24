from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike


def make_rng(seed_or_rng: int | np.random.Generator | None = None) -> np.random.Generator:
    if isinstance(seed_or_rng, np.random.Generator):
        return seed_or_rng
    return np.random.default_rng(seed_or_rng)


def sample_from_distribution(
    a: ArrayLike,
    tau: ArrayLike,
    n_samples: int,
    sigma: float,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    weights = np.asarray(a, dtype=float)
    positions = np.asarray(tau, dtype=float)
    generator = make_rng(rng)
    classes = generator.choice(len(weights), size=int(n_samples), p=weights)
    samples = np.zeros(int(n_samples), dtype=float)
    for k in range(len(weights)):
        mask = classes == k
        samples[mask] = generator.normal(positions[k], sigma, size=int(np.sum(mask)))
    return samples


def pdf_mixture_gaussians(x: ArrayLike, a: ArrayLike, tau: ArrayLike, sigma: float) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    scalar_input = values.ndim == 0
    values = np.array(values, ndmin=1)
    out = np.zeros_like(values, dtype=float)
    for ak, tauk in zip(np.asarray(a, dtype=float), np.asarray(tau, dtype=float)):
        out += ak * (1.0 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-0.5 * ((values - tauk) / sigma) ** 2)
    return out[0] if scalar_input else out


def kl_divergence_monte_carlo(
    a_p: ArrayLike,
    tau_p: ArrayLike,
    a_q: ArrayLike,
    tau_q: ArrayLike,
    sigma: float,
    n_mc: int = 1000,
    rng: int | np.random.Generator | None = None,
) -> float:
    samples = sample_from_distribution(a_p, tau_p, n_mc, sigma, rng=rng)
    p_vals = pdf_mixture_gaussians(samples, a_p, tau_p, sigma)
    q_vals = pdf_mixture_gaussians(samples, a_q, tau_q, sigma)
    eps = 1e-30
    return float(np.mean(np.log((p_vals + eps) / (q_vals + eps))))


@lru_cache(maxsize=None)
def _gauss_hermite_rule(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.hermite.hermgauss(int(n_points))


@lru_cache(maxsize=None)
def _legendre_rule(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(int(n_points))


def kl_divergence_gauss_hermite(
    a_p: ArrayLike,
    tau_p: ArrayLike,
    a_q: ArrayLike,
    tau_q: ArrayLike,
    sigma: float,
    n_points: int = 80,
) -> float:
    weights_p = np.asarray(a_p, dtype=float)
    p_tau = np.asarray(tau_p, dtype=float)
    nodes, weights = _gauss_hermite_rule(int(n_points))
    x = p_tau[:, None] + np.sqrt(2.0) * float(sigma) * nodes[None, :]
    quadrature_weights = weights_p[:, None] * weights[None, :] / np.sqrt(np.pi)
    p_vals = pdf_mixture_gaussians(x.ravel(), weights_p, p_tau, sigma).reshape(x.shape)
    q_vals = pdf_mixture_gaussians(x.ravel(), a_q, tau_q, sigma).reshape(x.shape)
    eps = 1e-300
    return float(np.sum(quadrature_weights * np.log((p_vals + eps) / (q_vals + eps))))


def kl_divergence_quadrature(
    a_p: ArrayLike,
    tau_p: ArrayLike,
    a_q: ArrayLike,
    tau_q: ArrayLike,
    sigma: float,
    n_quad: int = 2048,
    bounds: tuple[float, float] | None = None,
    tail_sigma: float = 10.0,
) -> float:
    p_tau = np.asarray(tau_p, dtype=float)
    q_tau = np.asarray(tau_q, dtype=float)
    if bounds is None:
        centers = np.concatenate((p_tau, q_tau))
        lo = float(np.min(centers) - float(tail_sigma) * float(sigma))
        hi = float(np.max(centers) + float(tail_sigma) * float(sigma))
    else:
        lo, hi = float(bounds[0]), float(bounds[1])
    if not hi > lo:
        raise ValueError("Quadrature bounds must satisfy max > min.")

    nodes, weights = _legendre_rule(int(n_quad))
    x = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
    p_vals = pdf_mixture_gaussians(x, a_p, p_tau, sigma)
    q_vals = pdf_mixture_gaussians(x, a_q, q_tau, sigma)
    eps = 1e-300
    integrand = p_vals * np.log((p_vals + eps) / (q_vals + eps))
    return float(0.5 * (hi - lo) * np.sum(weights * integrand))
