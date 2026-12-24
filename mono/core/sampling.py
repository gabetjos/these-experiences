"""Random problem construction shared across experiments."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .metrics import torus_difference
from .model import FourierSpikeModel


def complex_normal(
    shape: int | tuple[int, ...], variance: float, rng: np.random.Generator
) -> NDArray[np.complex128]:
    standard_deviation = math.sqrt(float(variance) / 2.0)
    return standard_deviation * (
        rng.standard_normal(shape) + 1.0j * rng.standard_normal(shape)
    )


def sample_separated_spikes(
    count: int, T: float, minimum_separation: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    taus: list[float] = []
    attempts = 0
    separation = float(minimum_separation)
    while len(taus) < count:
        candidate = float(rng.uniform(0.0, T))
        if all(abs(torus_difference(candidate - value, T)) >= separation for value in taus):
            taus.append(candidate)
        attempts += 1
        if attempts == 10_000:
            separation *= 0.9
            attempts = 0
    return np.sort(np.asarray(taus))


def sample_spikes_with_exact_minimum_separation(
    count: int, T: float, separation: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    if T <= count * separation:
        raise ValueError("T must exceed count * separation.")
    slack = T - count * separation
    gaps = np.empty(count)
    gaps[0] = separation
    if count > 1:
        gaps[1:] = separation + rng.dirichlet(np.ones(count - 1)) * slack
    rng.shuffle(gaps)
    taus = np.concatenate([[0.0], np.cumsum(gaps[:-1])])
    taus = (taus + rng.uniform(0.0, T)) % T
    return np.sort(taus)


def sample_amplitudes(
    count: int,
    rng: np.random.Generator,
    *,
    unit_modulus: bool = False,
    dynamic_range: float | None = None,
) -> NDArray[np.complex128]:
    if dynamic_range is not None:
        magnitudes = np.linspace(1.0, float(dynamic_range), count)
        rng.shuffle(magnitudes)
    elif unit_modulus:
        magnitudes = np.ones(count)
    else:
        magnitudes = 0.5 + rng.random(count)
    phases = rng.uniform(0.0, 2.0 * np.pi, count)
    return magnitudes * np.exp(1.0j * phases)


def draw_problem(
    *,
    count: int,
    N: int,
    T: float,
    psf: str,
    psf_params: dict[str, float] | None,
    minimum_separation: float,
    rng: np.random.Generator,
    dynamic_range: float | None = None,
    unit_modulus: bool = False,
) -> tuple[FourierSpikeModel, NDArray[np.float64], NDArray[np.complex128]]:
    model = FourierSpikeModel(N=N, T=T, psf=psf, psf_params=psf_params)
    taus = sample_separated_spikes(count, T, minimum_separation, rng)
    amplitudes = sample_amplitudes(
        count, rng, unit_modulus=unit_modulus, dynamic_range=dynamic_range
    )
    return model, taus, amplitudes


def noisy_measurement(
    model: FourierSpikeModel,
    taus: ArrayLike,
    amplitudes: ArrayLike,
    snr_db: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.complex128], float, NDArray[np.complex128]]:
    clean = model.forward(taus, amplitudes)
    variance = float(np.linalg.norm(clean) ** 2 / (model.N * 10.0 ** (snr_db / 10.0)))
    noise = complex_normal(clean.shape, variance, rng)
    return clean + noise, variance, noise


def normalized_noise(
    clean: ArrayLike, snr_db: float, rng: np.random.Generator
) -> NDArray[np.complex128]:
    signal = np.asarray(clean, dtype=np.complex128)
    noise = rng.normal(size=signal.shape) + 1.0j * rng.normal(size=signal.shape)
    noise /= np.linalg.norm(noise)
    return np.linalg.norm(signal) * 10.0 ** (-snr_db / 20.0) * noise
