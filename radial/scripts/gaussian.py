"""Gaussian enclosures for d=2, E=1, T=2*Delta, nodes {0,Delta}^2.

Run from any working directory. No spectral truncation is introduced.
GKM: proofs of Theorems 1-2, equations (3.6)-(3.11).
The box half-width Delta/sqrt(2) uses Euclidean separation alone.
"""

from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import erfc, jv

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.cwd()
COLUMNS = (
    "Delta radial_lower radial_upper gkm_lower gkm_upper actual_lower actual_upper"
)


def row(delta):
    def integrand(r):
        z = np.pi * delta * r
        j, k = jv(0, z), jv(1, z)
        u = (
            2 * r / delta / (np.pi * (z * (j * j + k * k) - j * k))
            if r
            else 4 / (np.pi * delta) ** 2
        )
        return 4 * np.pi**2 * r * np.exp(-np.pi * r * r) * u

    w, error = quad(integrand, 0, np.inf, epsabs=2e-11, epsrel=2e-12, limit=400)
    with mp.workdps(110):
        d = mp.mpf(float(delta))
        q = mp.exp(-mp.pi * d * d / 2)
        p, t = mp.jtheta(3, 0, q), mp.jtheta(4, 0, q)
        gl, gu = max(0, 2 * p * t - p * p), p * p
        # Poisson summation: the tensor-product Gram has extrema Q(Delta)^2, P(Delta)^2.
        q2 = mp.exp(-mp.pi * d * d)
        al, au = mp.jtheta(4, 0, q2) ** 2, mp.jtheta(3, 0, q2) ** 2
        rl, ru = max(0, 1 - w), 1 + w
        result = [d, rl, ru, gl, gu, al, au]
    return np.asarray(result, dtype=float), error


def direct_check(delta, expected):
    # Independently form the one-dimensional sampled Gram; tensor its 2x2 block.
    T = 2 * delta
    N = int(np.ceil(7 * T))
    n = np.arange(-N, N + 1)
    v = np.exp(-np.pi * (n / T) ** 2)
    diagonal = v.sum() / T
    off = (v * np.cos(np.pi * n)).sum() / T
    block = np.array([[diagonal, off], [off, diagonal]])
    eig = np.linalg.eigvalsh(np.kron(block, block))
    tail = T * erfc(np.sqrt(np.pi) * N / T)
    remainder = 8 * tail * (v.sum() + tail) / T**2
    err = max(abs(eig[[0, -1]] - expected))
    assert err < 2e-13
    return err, remainder


def main():
    grid = np.unique(np.r_[np.geomspace(0.75, 8, 161), 1.0, 1.25, 2.0, 4.0])
    rows = np.array([row(d)[0] for d in grid])
    errors = [direct_check(d, values[-2:])[0] for d, values in zip(grid, rows)]
    assert np.all(rows[:, 1] <= rows[:, 3] + 2e-13)
    assert np.all(rows[:, 3] <= rows[:, 5] + 2e-13)
    assert np.all(rows[:, 6] <= rows[:, 4] + 2e-13)
    assert np.all(rows[:, 4] <= rows[:, 2] + 2e-13)
    np.savetxt(
        DATA / "comparison_gaussian_dense.dat",
        rows,
        fmt="%.17g",
        header=COLUMNS,
        comments="",
    )
    print(f"{len(rows)} Gaussian separations, maximum Gram error {max(errors):.2e}")


if __name__ == "__main__":
    main()
