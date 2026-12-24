"""Continuous and bandlimited Gaussian spectral constants."""

from __future__ import annotations

import numpy as np


def gaussian_fourier(f: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-2.0 * (np.pi * float(sigma) * np.asarray(f)) ** 2)


def continuous_gaussian_constants(
    sigma: float, *, fmax: float, grid_size: int
) -> tuple[np.ndarray, np.ndarray, float]:
    frequencies = np.linspace(-float(fmax), float(fmax), int(grid_size))
    spacing = frequencies[1] - frequencies[0]
    response = gaussian_fourier(frequencies, sigma)
    energies: list[float] = []
    rhos: list[float] = []
    for order in (0, 1, 2):
        spectrum = (2.0 * np.pi * frequencies) ** (2 * order) * np.abs(response) ** 2
        integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        energy = float(integrate(spectrum, frequencies))
        variation = float(
            integrate(np.abs(np.gradient(spectrum, spacing)), frequencies)
        )
        energies.append(energy)
        rhos.append(variation / energy)
    energy_array = np.asarray(energies)
    rho_array = np.asarray(rhos)
    return energy_array, rho_array, float(np.max(rho_array))


from functools import lru_cache


@lru_cache(maxsize=256)
def band_constants(bandwidth, sigma):
    """Integrate the truncated Gaussian PSD, counting both endpoint jumps."""
    f = np.linspace(-bandwidth / 2, bandwidth / 2, 65537)
    psd = gaussian_fourier(f, sigma) ** 2
    energies, rhos = [], []
    for p in range(3):
        values = (2 * np.pi * f) ** (2 * p) * psd
        integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        energy = integrate(values, f)
        energies.append(energy)
        rhos.append((2 * values[-1] + np.abs(np.diff(values)).sum()) / energy)
    return np.array(energies), np.array(rhos), max(rhos)
