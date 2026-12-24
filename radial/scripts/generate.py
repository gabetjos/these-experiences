"""Compute the low-pass spectral bounds and the radial cost in dimension eight."""

from pathlib import Path

import numpy as np
from scipy.special import gamma, jv

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.cwd()


def cost(d, rho, delta=1.0):
    """Holt–Vaaler total-gap cost of a ball of radius rho."""
    rho = np.asarray(rho, dtype=float)
    if d == 1:
        return np.full_like(rho, 1 / delta)
    z = np.pi * delta * rho
    nu = (d - 2) / 2
    a, b = jv(nu, z), jv(nu + 1, z)
    denominator = np.pi * (z * (a * a + b * b) - (d - 1) * a * b)
    out = np.empty_like(rho)
    small = z < 1e-3
    origin = d * 2.0 ** (d - 1) * gamma(d / 2) ** 2 / np.pi**d / delta**d
    # Expansion derived by integrating the small-argument Bessel product.
    out[small] = origin * (1 + (d - 1) * z[small] ** 2 / (d * (d + 2)))
    out[~small] = 2 / delta * rho[~small] ** (d - 1) / denominator[~small]
    return out


def elementary(d, rho, delta=1.0):
    rho = np.asarray(rho)
    r0 = (d - 1) / (np.pi * delta)
    alpha = d * 2.0 ** (d - 1) * gamma(d / 2) ** 2 / np.pi**d / delta**d
    return np.where(
        rho <= r0,
        alpha + (2 / delta * r0 ** (d - 1) - alpha) * rho / r0,
        2 / delta * rho ** (d - 1),
    )


def frequencies(d, T, R=1.0):
    """Integer lattice points and midpoint weights, including boundary samples."""
    n = int(np.ceil(R * T))
    k = np.indices((2 * n + 1,) * d, dtype=np.int16).reshape(d, -1).T - n
    radius2 = np.sum(k.astype(float) ** 2, axis=1)
    boundary = np.isclose(radius2, (R * T) ** 2, rtol=0, atol=1e-10)
    keep = (radius2 < (R * T) ** 2) | boundary
    weights = np.where(boundary[keep], 0.5, 1.0)
    return k[keep], weights


def grid_deviation(d, separation):
    """Exact character diagonalization for nodes {0,Delta}^d, T=2*Delta, R=1."""
    T = 2 * separation
    k, weights = frequencies(d, T)
    parity = (k % 2) @ (2 ** np.arange(d))
    counts = np.bincount(parity, weights=weights, minlength=2**d)
    energy = np.pi ** (d / 2) / gamma(d / 2 + 1)
    eigenvalues = 2**d * counts / (T**d * energy)
    return np.max(np.abs(eigenvalues - 1))


def main():
    DATA.mkdir(exist_ok=True)
    x = np.geomspace(0.25, 8, 241)
    empirical_x = np.geomspace(0.25, 8, 65)
    ratios = []
    for d in (1, 2, 3, 4):
        bound = 1 / (2 * x) if d == 1 else d * cost(d, x) / x**d
        np.savetxt(
            DATA / f"lowpass_bound_d{d}.dat",
            np.c_[x, bound],
            header="RDelta bound",
            comments="",
        )
        y = np.array([grid_deviation(d, s) for s in empirical_x])
        eb = (
            1 / (2 * empirical_x)
            if d == 1
            else d * cost(d, empirical_x) / empirical_x**d
        )
        np.savetxt(
            DATA / f"lowpass_empirical_d{d}.dat",
            np.c_[empirical_x, y],
            header="RDelta deviation",
            comments="",
        )
        ratios.extend((y / eb).tolist())
        if np.any(y > eb * (1 + 1e-10)):
            raise AssertionError(f"Spectral bound violated in dimension {d}")
    rho = np.unique(np.r_[0.0, np.geomspace(0.001, 8, 301), 7 / np.pi])
    exact = cost(8, rho)
    simp = elementary(8, rho)
    np.savetxt(
        DATA / "elementary_d8.dat",
        np.c_[rho, exact, simp, rho**7, np.full_like(rho, cost(8, 0)), simp / exact],
        header="rho exact elementary asymptotic origin ratio",
        comments="",
    )
    print("Wrote low-pass and elementary-cost data to", DATA)


if __name__ == "__main__":
    main()
