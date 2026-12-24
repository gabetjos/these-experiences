"""Fourier spike model and its shared differential operators."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]


class FourierSpikeModel:
    r"""Model ``y = G V_tau a + z`` on the odd grid ``{-n,...,n}/T``.

    The class is the single source of truth for the forward operator, gradient,
    Jacobian Gauss-Newton Hessian, residual Hessian, autocorrelations, and the
    spectral constants used by the diagonal preconditioner.
    """

    def __init__(
        self,
        N: int = 65,
        T: float = 1.0,
        psf: str = "identity",
        psf_params: Mapping[str, float] | None = None,
    ) -> None:
        if N < 3 or N % 2 != 1:
            raise ValueError("N must be an odd integer greater than or equal to 3.")
        if T <= 0:
            raise ValueError("T must be positive.")

        self.psf = psf
        self.psf_params = dict(psf_params or {})
        self.N = int(N)
        self.n = (self.N - 1) // 2
        self.T = float(T)
        self.indices = np.arange(-self.n, self.n + 1)
        self.frequencies = self.indices / self.T
        self.lambda_diag = -2.0j * np.pi * self.frequencies
        self.g_hat = self._sample_psf(psf, psf_params)
        self._dense_G: ComplexArray | None = None
        self._dense_Lambda: ComplexArray | None = None

        derivative_spectra = [
            self.g_hat,
            self.lambda_diag * self.g_hat,
            self.lambda_diag**2 * self.g_hat,
        ]
        self.energies = np.asarray(
            [np.sum(np.abs(values) ** 2) / self.T for values in derivative_spectra],
            dtype=float,
        )
        self.rho_values = np.asarray(
            [self._total_variation(np.abs(values) ** 2) / energy if energy > 0 else np.inf
             for values, energy in zip(derivative_spectra, self.energies)],
            dtype=float,
        )

    @property
    def band_rho(self):
        from .spectral import band_constants
        if self.psf not in ("identity", "gaussian"):
            raise ValueError("A continuous spectral model is required for Safe")
        sigma = self.psf_params.get("sigma", 0.2) if self.psf == "gaussian" else 0.
        return band_constants(self.N / self.T, sigma)[2]

    @property
    def Eg(self) -> float:
        return float(self.energies[0])

    @property
    def Eg1(self) -> float:
        return float(self.energies[1])

    @property
    def Eg2(self) -> float:
        return float(self.energies[2])

    @property
    def rho(self) -> float:
        return float(np.max(self.rho_values))

    def _sample_psf(
        self, psf: str, params: Mapping[str, float] | None
    ) -> ComplexArray:
        params = {} if params is None else dict(params)
        f = self.frequencies
        if psf == "identity":
            values = np.ones(self.N)
        elif psf == "gaussian":
            sigma = float(params.get("sigma", 0.2))
            values = np.exp(-0.5 * (2.0 * np.pi * sigma * f) ** 2)
        elif psf == "rect":
            half_width = float(params.get("B", 0.3))
            values = (np.abs(f) <= half_width).astype(float)
        elif psf == "triangle":
            half_width = float(params.get("B", 0.3))
            if half_width <= 0:
                raise ValueError("The triangular PSF bandwidth must be positive.")
            values = np.maximum(1.0 - np.abs(f) / half_width, 0.0)
        else:
            raise ValueError(f"Unknown PSF: {psf!r}")
        return np.asarray(values, dtype=np.complex128)

    @staticmethod
    def _total_variation(values: FloatArray) -> float:
        if values.size == 0:
            return 0.0
        return float(abs(values[0]) + np.sum(np.abs(np.diff(values))) + abs(values[-1]))

    def vandermonde(self, taus: ArrayLike) -> ComplexArray:
        tau = np.asarray(taus, dtype=float).reshape(-1)
        return np.exp(-2.0j * np.pi * np.outer(self.frequencies, tau))

    def forward(self, taus: ArrayLike, amplitudes: ArrayLike) -> ComplexArray:
        V = self.vandermonde(taus)
        a = np.asarray(amplitudes, dtype=np.complex128).reshape(-1)
        return self.g_hat * (V @ a)

    def residual(self, y: ArrayLike, taus: ArrayLike, amplitudes: ArrayLike) -> ComplexArray:
        return self.forward(taus, amplitudes) - np.asarray(y, dtype=np.complex128).reshape(-1)

    def prepare_manuscript_backend(self) -> None:
        """Cache the dense diagonal operators used in the runtime benchmark."""
        if self._dense_G is None:
            self._dense_G = np.diag(self.g_hat)
            self._dense_Lambda = np.diag(self.lambda_diag)

    def jacobian_blocks(
        self,
        taus: ArrayLike,
        amplitudes: ArrayLike,
        *,
        implementation: str = "efficient",
    ) -> tuple[ComplexArray, ComplexArray]:
        V = self.vandermonde(taus)
        a = np.asarray(amplitudes, dtype=np.complex128).reshape(-1)
        if implementation == "efficient":
            Ja = self.g_hat[:, None] * V
            Jtau = (self.lambda_diag * self.g_hat)[:, None] * V * a[None, :]
        elif implementation == "manuscript":
            self.prepare_manuscript_backend()
            assert self._dense_G is not None and self._dense_Lambda is not None
            Ja = self._dense_G @ V
            Jtau = self._dense_G @ (self._dense_Lambda @ V) @ np.diag(a)
        else:
            raise ValueError("implementation must be 'efficient' or 'manuscript'")
        return Ja, Jtau

    def gradient(
        self,
        y: ArrayLike,
        taus: ArrayLike,
        amplitudes: ArrayLike,
        *,
        scale: float = 1.0,
        implementation: str = "efficient",
    ) -> ComplexArray:
        residual = self.residual(y, taus, amplitudes)
        return self.gradient_from_residual(
            residual, taus, amplitudes, scale=scale, implementation=implementation
        )

    def gradient_from_residual(
        self,
        residual: ArrayLike,
        taus: ArrayLike,
        amplitudes: ArrayLike,
        *,
        scale: float = 1.0,
        implementation: str = "efficient",
    ) -> ComplexArray:
        """Evaluate the shared gradient when the residual is already available."""
        Ja, Jtau = self.jacobian_blocks(
            taus, amplitudes, implementation=implementation
        )
        return float(scale) * np.concatenate(
            [Ja.conj().T @ np.asarray(residual), Jtau.conj().T @ np.asarray(residual)]
        )

    def gauss_newton_hessian(
        self,
        taus: ArrayLike,
        amplitudes: ArrayLike,
        *,
        scale: float = 1.0,
        implementation: str = "efficient",
    ) -> ComplexArray:
        if implementation == "efficient":
            Ja, Jtau = self.jacobian_blocks(taus, amplitudes)
            J = np.hstack([Ja, Jtau])
            return float(scale) * (J.conj().T @ J)
        if implementation == "manuscript":
            self.prepare_manuscript_backend()
            assert self._dense_G is not None and self._dense_Lambda is not None
            V = self.vandermonde(taus)
            A = np.diag(np.asarray(amplitudes, dtype=np.complex128).reshape(-1))
            weighted = self._dense_G.conj().T @ self._dense_G
            Haa = V.conj().T @ weighted @ V
            Hat = V.conj().T @ weighted @ (self._dense_Lambda @ V) @ A
            Hta = A.conj().T @ (
                V.conj().T @ self._dense_Lambda.conj().T @ weighted @ V
            )
            Htt = A.conj().T @ (
                V.conj().T
                @ self._dense_Lambda.conj().T
                @ weighted
                @ (self._dense_Lambda @ V)
            ) @ A
            return float(scale) * np.block([[Haa, Hat], [Hta, Htt]])
        raise ValueError("implementation must be 'efficient' or 'manuscript'")

    def gauss_newton_blocks(
        self,
        taus: ArrayLike,
        amplitudes: ArrayLike,
        *,
        scale: float = 1.0,
        implementation: str = "efficient",
    ) -> tuple[ComplexArray, ComplexArray]:
        Ja, Jtau = self.jacobian_blocks(
            taus, amplitudes, implementation=implementation
        )
        return (
            float(scale) * (Ja.conj().T @ Ja),
            float(scale) * (Jtau.conj().T @ Jtau),
        )

    def residual_hessian(
        self, y: ArrayLike, taus: ArrayLike, amplitudes: ArrayLike
    ) -> ComplexArray:
        residual = self.residual(y, taus, amplitudes)
        V = self.vandermonde(taus)
        a = np.asarray(amplitudes, dtype=np.complex128).reshape(-1)
        v1 = V.conj().T @ (np.conj(self.lambda_diag) * np.conj(self.g_hat) * residual)
        v2 = np.conj(a) * (
            V.conj().T
            @ (np.conj(self.lambda_diag) ** 2 * np.conj(self.g_hat) * residual)
        )
        r = a.size
        zero = np.zeros((r, r), dtype=np.complex128)
        cross = np.diag(v1)
        return np.block([[zero, cross], [cross.conj().T, np.diag(v2)]])

    def hessian(self, y: ArrayLike, taus: ArrayLike, amplitudes: ArrayLike) -> ComplexArray:
        return self.gauss_newton_hessian(taus, amplitudes) + self.residual_hessian(
            y, taus, amplitudes
        )

    def autocorrelation(self, t: ArrayLike, order: int = 0) -> ComplexArray:
        if order not in (0, 1, 2):
            raise ValueError("order must be 0, 1, or 2")
        spectrum = np.abs((self.lambda_diag**order) * self.g_hat) ** 2
        t_array = np.asarray(t)
        exponentials = np.exp(
            -2.0j * np.pi * np.outer(self.frequencies, t_array.reshape(-1))
        )
        values = (spectrum[:, None] * exponentials).sum(axis=0) / self.T
        return values.reshape(t_array.shape)
