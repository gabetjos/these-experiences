"""One PGD implementation shared by all numerical experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .model import FourierSpikeModel
from .safe import correct, initial_margin


Preconditioner = Literal["none", "full", "block", "diag"]
LinearSolver = Literal["solve", "pinv"]


@dataclass
class PGDResult:
    taus: NDArray[np.float64]
    amplitudes: NDArray[np.complex128]
    losses: NDArray[np.float64]
    residual_norms: NDArray[np.float64]
    tau_history: NDArray[np.float64]
    amplitude_history: NDArray[np.complex128]


def _linear_solve(
    matrix: NDArray[np.complex128],
    rhs: NDArray[np.complex128],
    *,
    solver: LinearSolver,
    rcond: float,
) -> NDArray[np.complex128]:
    if solver == "pinv":
        return np.linalg.pinv(matrix, rcond=rcond) @ rhs
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(matrix, rhs, rcond=None)[0]


def pgd_step(
    model: FourierSpikeModel,
    y: ArrayLike,
    taus: ArrayLike,
    amplitudes: ArrayLike,
    *,
    preconditioner: Preconditioner,
    step_size: float | tuple[float, float] = 1.0,
    loss_scale: float = 1.0,
    solver: LinearSolver = "solve",
    rcond: float = 1e-12,
    real_tau_gradient: bool = False,
    safe_margin: float = 0.0,
    gradient_override: ArrayLike | None = None,
    implementation: str = "efficient",
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Perform one projected gradient step for any manuscript preconditioner."""
    tau = np.asarray(taus, dtype=float).reshape(-1)
    amp = np.asarray(amplitudes, dtype=np.complex128).reshape(-1)
    r = amp.size
    gradient = (
        model.gradient(
            y, tau, amp, scale=loss_scale, implementation=implementation
        )
        if gradient_override is None
        else np.asarray(gradient_override, dtype=np.complex128).copy()
    )
    if real_tau_gradient:
        gradient[r:] = np.real(gradient[r:])

    if preconditioner == "none":
        lr_a, lr_tau = (
            (float(step_size), float(step_size))
            if np.isscalar(step_size)
            else (float(step_size[0]), float(step_size[1]))
        )
        direction = np.concatenate([lr_a * gradient[:r], lr_tau * gradient[r:]])
    elif preconditioner == "diag":
        amplitude_diagonal = np.full(r, float(loss_scale) * model.T * model.Eg)
        delay_diagonal = float(loss_scale) * model.T * model.Eg1 * np.abs(amp) ** 2
        diagonal = np.concatenate([amplitude_diagonal, delay_diagonal])
        direction = np.divide(gradient, diagonal, out=np.zeros_like(gradient), where=diagonal != 0)
        direction = float(step_size) * direction
    else:
        if preconditioner == "full":
            hessian = model.gauss_newton_hessian(
                tau, amp, scale=loss_scale, implementation=implementation
            )
            direction = _linear_solve(hessian, gradient, solver=solver, rcond=rcond)
        elif preconditioner == "block":
            Haa, Htt = model.gauss_newton_blocks(
                tau, amp, scale=loss_scale, implementation=implementation
            )
            direction = np.concatenate(
                [
                    _linear_solve(
                        Haa, gradient[:r], solver=solver, rcond=rcond
                    ),
                    _linear_solve(
                        Htt, gradient[r:], solver=solver, rcond=rcond
                    ),
                ]
            )
        else:
            raise ValueError(f"Unknown preconditioner: {preconditioner!r}")
        direction = float(step_size) * direction

    theta = np.concatenate([amp, tau.astype(np.complex128)]) - direction
    tau_new = correct(np.real(theta[r:]), theta[:r], model.T, safe_margin)
    return tau_new, theta[:r]


def run_pgd(
    model: FourierSpikeModel,
    y: ArrayLike,
    taus0: ArrayLike,
    amplitudes0: ArrayLike,
    *,
    preconditioner: Preconditioner,
    max_iter: int,
    step_size: float | tuple[float, float] = 1.0,
    loss_scale: float = 1.0,
    solver: LinearSolver = "solve",
    rcond: float = 1e-12,
    safe: bool = False,
    loss_tolerance: float | None = None,
    wrap_period: float | None = None,
    real_tau_gradient: bool = False,
    implementation: str = "efficient",
) -> PGDResult:
    tau = np.asarray(taus0, dtype=float).reshape(-1).copy()
    amp = np.asarray(amplitudes0, dtype=np.complex128).reshape(-1).copy()
    y_array = np.asarray(y, dtype=np.complex128).reshape(-1)

    losses: list[float] = []
    residual_norms: list[float] = []
    tau_history: list[NDArray[np.float64]] = []
    amplitude_history: list[NDArray[np.complex128]] = []
    margin = initial_margin(tau, model.T, model.band_rho) if safe else 0.0
    previous_loss = np.inf

    for _ in range(int(max_iter)):
        residual = model.residual(y_array, tau, amp)
        current_loss = 0.5 * float(np.linalg.norm(residual) ** 2)
        losses.append(current_loss)
        residual_norms.append(float(np.linalg.norm(residual)))
        tau_history.append(tau.copy())
        amplitude_history.append(amp.copy())

        if loss_tolerance is not None and abs(previous_loss - current_loss) < loss_tolerance * (
            1.0 + previous_loss
        ):
            break
        previous_loss = current_loss

        tau, amp = pgd_step(
            model,
            y_array,
            tau,
            amp,
            preconditioner=preconditioner,
            step_size=step_size,
            loss_scale=loss_scale,
            solver=solver,
            rcond=rcond,
            real_tau_gradient=real_tau_gradient,
            implementation=implementation,
            safe_margin=margin,
        )
        if wrap_period is not None:
            tau %= float(wrap_period)

    return PGDResult(
        taus=tau,
        amplitudes=amp,
        losses=np.asarray(losses),
        residual_norms=np.asarray(residual_norms),
        tau_history=np.asarray(tau_history),
        amplitude_history=np.asarray(amplitude_history),
    )


def run_variable_projection(
    model: FourierSpikeModel,
    y: ArrayLike,
    taus0: ArrayLike,
    *,
    max_iter: int,
    step_size: float,
    loss_scale: float = 1.0,
    rcond: float = 1e-10,
    wrap_period: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    from .initialization import least_squares_amplitudes

    tau = np.asarray(taus0, dtype=float).copy()
    y_array = np.asarray(y, dtype=np.complex128)
    for _ in range(int(max_iter)):
        amp = least_squares_amplitudes(model, y_array, tau, rcond=rcond)
        grad_tau = model.gradient(y_array, tau, amp, scale=loss_scale)[amp.size :]
        tau = np.real(tau.astype(np.complex128) - float(step_size) * grad_tau)
        if wrap_period is not None:
            tau %= float(wrap_period)
        if not np.all(np.isfinite(tau)):
            break
    return tau, least_squares_amplitudes(model, y_array, tau, rcond=rcond)
