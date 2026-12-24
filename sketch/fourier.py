from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def fce_1d(data: ArrayLike, freqs: ArrayLike, *, sign: int = 1) -> np.ndarray:
    samples = np.asarray(data)
    f = np.asarray(freqs)
    return np.mean(np.exp(sign * 2j * np.pi * np.outer(f, samples)), axis=1)


def empirical_characteristic_function(data: ArrayLike, freqs: ArrayLike) -> np.ndarray:
    return fce_1d(data, freqs, sign=-1)


def generate_signal_1d(a: ArrayLike, tau: ArrayLike, freqs: ArrayLike, g_hat: ArrayLike, *, sign: int = -1) -> np.ndarray:
    amplitudes = np.asarray(a, dtype=float)
    positions = np.asarray(tau, dtype=float)
    f = np.asarray(freqs, dtype=float)
    g = np.asarray(g_hat)
    y = np.zeros_like(f, dtype=np.complex128)
    for al, taul in zip(amplitudes, positions):
        y += al * g * np.exp(sign * 2j * np.pi * f * taul)
    return y
