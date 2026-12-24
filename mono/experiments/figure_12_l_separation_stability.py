from __future__ import annotations

from pathlib import Path

import numpy as np

from mono.core.algorithms import pgd_step
from mono.core.safe import initial_margin
from mono.core.initialization import least_squares_amplitudes
from mono.core.io import save_bundle
from mono.core.metrics import s_error
from mono.core.model import FourierSpikeModel
from mono.core.sampling import normalized_noise, sample_amplitudes, sample_spikes_with_exact_minimum_separation
from mono.core.spectral import continuous_gaussian_constants

from ._shared import profile_value


METHODS = ("Full", "BlockDiag", "Diag")
PRECONDITIONERS = ("full", "block", "diag")


def _weighted_error(model, energy, amp, tau, amp_true, tau_true):
    return s_error(
        amp,
        tau,
        amp_true,
        tau_true,
        T=model.T,
        amplitude_scale=np.sqrt(model.T * energy[0]),
        delay_scale=np.sqrt(model.T * energy[1]),
    )


def _until_reduction(model, energy, y, amp0, tau0, amp_true, tau_true, preconditioner, max_iter, safe):
    margin = initial_margin(tau0, model.T, model.band_rho) if safe else 0.0
    amp, tau = amp0.copy(), tau0.copy()
    initial = _weighted_error(model, energy, amp, tau, amp_true, tau_true)
    threshold = 1e-8 * initial
    for iteration in range(1, max_iter + 1):
        tau, amp = pgd_step(
            model,
            y,
            tau,
            amp,
            preconditioner=preconditioner,
            safe_margin=margin,
            solver="pinv",
            rcond=1e-12,
        )
        error = _weighted_error(model, energy, amp, tau, amp_true, tau_true)
        if not np.isfinite(error) or error > 1e14:
            return np.nan
        if error <= threshold:
            return float(iteration)
    return np.nan


def _until_plateau(model, energy, y, amp0, tau0, amp_true, tau_true, preconditioner, max_iter, safe):
    margin = initial_margin(tau0, model.T, model.band_rho) if safe else 0.0
    amp, tau = amp0.copy(), tau0.copy()
    previous = _weighted_error(model, energy, amp, tau, amp_true, tau_true)
    stable = 0
    for iteration in range(1, max_iter + 1):
        tau, amp = pgd_step(
            model,
            y,
            tau,
            amp,
            preconditioner=preconditioner,
            safe_margin=margin,
            solver="pinv",
            rcond=1e-12,
        )
        error = _weighted_error(model, energy, amp, tau, amp_true, tau_true)
        if not np.isfinite(error) or error > 1e14:
            return error, iteration
        relative_change = abs(error - previous) / max(error, previous, 1e-300)
        stable = stable + 1 if iteration >= 5 and relative_change <= 1e-3 else 0
        if stable >= 5:
            return error, iteration
        previous = error
    return previous, max_iter


def generate(path: Path, *, profile: str = "these", safe: bool = False, wide: bool = False, force: bool = False) -> Path:
    separation_ratios = np.asarray(
        profile_value(profile, [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 6.0], [1.0, 3.0]),
        dtype=float,
    )
    trials = int(profile_value(profile, 100, 2))
    max_iter = int(profile_value(profile, 200, 5))
    spectral_grid = int(profile_value(profile, 200_001, 20_001))
    energy, rho_values, rho = continuous_gaussian_constants(
        0.1, fmax=20.0, grid_size=spectral_grid
    )
    separations = separation_ratios * rho
    T = max(65.0, 1.25 * 5 * float(np.max(separations)))
    N = int(np.ceil(T))
    if N % 2 == 0:
        N += 1
    if safe or wide:
        from mono.core.spectral import band_constants
        energy, rho_values, rho = band_constants(1.0, 0.1)
        if wide:
            T = N = 731
            separations = rho * np.array([2.25, 3, 4, 5, 6])
        separation_ratios = separations / rho
    model = FourierSpikeModel(N=N, T=T, psf="gaussian", psf_params={"sigma": 0.1})
    rng = np.random.default_rng(123)
    iterations = np.full((3, separation_ratios.size, trials), np.nan)
    displacement = np.full_like(iterations, np.nan)
    stopping_iterations = np.zeros_like(iterations)

    for separation_index, separation in enumerate(separations):
        for trial in range(trials):
            truth = sample_spikes_with_exact_minimum_separation(5, T, float(separation), rng)
            amplitudes_true = sample_amplitudes(5, rng, unit_modulus=True)
            clean = model.forward(truth, amplitudes_true)
            perturbation = 1e-3 if wide else 0.05 * separation
            tau0 = truth + rng.uniform(-perturbation, perturbation, size=5)
            amp0 = least_squares_amplitudes(model, clean, tau0, rcond=1e-12)
            noise = normalized_noise(clean, 60.0, rng)
            noisy = clean + noise
            tau0_noise = truth.copy()
            amp0_noise = least_squares_amplitudes(model, noisy, tau0_noise, rcond=1e-12)
            for method_index, preconditioner in enumerate(PRECONDITIONERS):
                iterations[method_index, separation_index, trial] = _until_reduction(
                    model, energy, clean, amp0, tau0, amplitudes_true, truth, preconditioner, max_iter, safe
                )
                error, stop = _until_plateau(
                    model,
                    energy,
                    noisy,
                    amp0_noise,
                    tau0_noise,
                    amplitudes_true,
                    truth,
                    preconditioner,
                    max_iter,
                    safe,
                )
                displacement[method_index, separation_index, trial] = error / max(np.linalg.norm(noise), 1e-300)
                stopping_iterations[method_index, separation_index, trial] = stop

    metadata = {
        "figure": 12,
        "seed": 123,
        "methods": list(METHODS),
        "preconditioners": list(PRECONDITIONERS),
        "r": 5,
        "N": N,
        "T": T,
        "B_effective": N / T,
        "gaussian_sigma": 0.1,
        "separation_ratios": separation_ratios.tolist(),
        "trials": trials,
        "maximum_iterations": max_iter,
        "reduction_target": 1e-8,
        "noise_snr_db": 60.0,
        "noise_plateau_relative_tolerance": 1e-3,
        "noise_plateau_patience": 5,
        "rho": rho,
        "rho_values": rho_values.tolist(),
        "spectral_energy": energy.tolist(),
        "profile": profile,
        "safeguard": safe,
    }
    return save_bundle(
        path,
        {
            "separation_ratio": separation_ratios,
            "iterations_to_target": iterations,
            "noise_displacement": displacement,
            "noise_stopping_iteration": stopping_iterations,
        },
        metadata,
        force=force,
    )
