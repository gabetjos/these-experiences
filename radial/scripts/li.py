"""Closed-disk sampling in two dimensions, with four nodes on a square."""

import argparse

import numpy as np
from generate import DATA, cost
from scipy.special import j0, j1, jn_zeros

FIRST_J0 = jn_zeros(0, 1)[0] / np.pi
FIRST_J1 = jn_zeros(1, 1)[0] / np.pi
LOW, HIGH = 0.65, 8.0
OUTPUT = DATA / "comparison_li.dat"


def shells():
    """Group frequencies by squared radius before applying the disk cutoff."""
    k = np.arange(-int(2 * HIGH), int(2 * HIGH) + 1)
    x, y = np.meshgrid(k, k)
    radius2 = (x * x + y * y).ravel()
    parity = ((x % 2) + 2 * (y % 2)).ravel()
    levels = np.unique(radius2[radius2 <= (2 * HIGH) ** 2])
    counts = [np.bincount(parity[radius2 <= level], minlength=4) for level in levels]
    return np.sqrt(levels) / 2, np.min(counts, axis=1)


def values(s, thresholds, minima):
    radial = np.maximum(0, 1 - 2 * cost(2, s) / s**2)
    # Use the left limit of Li (2.3) at the second Bessel zero.
    # Every alpha approaching it from below is admissible when s >= FIRST_J1.
    alpha = np.minimum(s, FIRST_J1)
    z = np.pi * alpha
    li = -4 * z * j0(z) / (np.pi**2 * alpha**2 * (2 * j1(z) - z * j0(z)))
    li[s <= FIRST_J0] = np.nan
    indices = np.searchsorted(thresholds, s, side="right") - 1
    exact = minima[indices] / (np.pi * s * s)
    return np.column_stack([s, radial, li, exact])


def jump_locations(thresholds, minima):
    jumps = thresholds[1:][np.diff(minima) > 0]
    return jumps[(jumps > LOW) & (jumps <= HIGH)]


def generate():
    thresholds, minima = shells()
    jumps = jump_locations(thresholds, minima)
    stops = np.unique(np.r_[LOW, jumps, HIGH])
    pieces = [
        np.geomspace(LOW, HIGH, 4001),
        [1, 2, 4, FIRST_J0, FIRST_J0 + 1e-10, FIRST_J1],
    ]
    for left, right in zip(stops[:-1], stops[1:]):
        intervals = int(np.ceil(400 * np.log(right / left)))
        pieces.extend(
            [
                np.geomspace(left, right, intervals + 1),
                [
                    right * (1 - 1e-9),
                    np.nextafter(right, left) if right < HIGH else right,
                ],
            ]
        )
    grid = np.unique(np.concatenate(pieces))
    rows = values(grid, thresholds, minima)
    # A separator and the closed-disk value share the right endpoint.
    indices = np.searchsorted(grid, jumps)
    separators = rows[indices].copy()
    separators[:, 3] = np.nan
    rows = np.insert(rows, indices, separators, axis=0)
    np.savetxt(
        OUTPUT,
        rows,
        fmt="%.17g",
        header="s radial_lower Li_lower lambda_min",
        comments="",
    )


def check():
    rows = np.loadtxt(OUTPUT, skiprows=1)
    s, radial, li, exact = rows.T
    thresholds, minima = shells()
    assert np.all(np.diff(s) >= 0)
    np.testing.assert_array_equal(
        s[np.isnan(exact)], jump_locations(thresholds, minima)
    )
    expected = values(s, thresholds, minima)
    expected[np.isnan(exact), 3] = np.nan
    np.testing.assert_allclose(rows, expected, atol=2e-13, rtol=0, equal_nan=True)
    # Independently assemble each distinct Fourier Gram matrix. The four columns
    # are the characters at (0,0), (Delta,0), (0,Delta), (Delta,Delta).
    k = np.arange(-int(2 * HIGH), int(2 * HIGH) + 1)
    x, y = np.meshgrid(k, k)
    x, y = x.ravel(), y.ravel()
    squared_radius = x * x + y * y
    fourier = np.column_stack(
        [np.ones(len(x)), (-1.0) ** x, (-1.0) ** y, (-1.0) ** (x + y)]
    )
    eigenvalues = []
    for radius in thresholds:
        inside = squared_radius <= round((2 * radius) ** 2)
        matrix = fourier[inside]
        eigenvalues.append(np.linalg.eigvalsh(matrix.T @ matrix)[0])
    finite = np.isfinite(exact)
    index = np.searchsorted(thresholds, s[finite], side="right") - 1
    direct = np.asarray(eigenvalues)[index] / (4 * np.pi * s[finite] ** 2)
    np.testing.assert_allclose(exact[finite], direct, atol=2e-13, rtol=0)
    assert np.all(radial[finite] <= direct + 2e-13)
    applicable = np.isfinite(li[finite])
    assert np.all(li[finite][applicable] <= direct[applicable] + 2e-13)
    print(
        f"{len(rows)} rows, {sum(finite)} finite spectral values, "
        f"{sum(~finite)} jumps. Maximum direct Gram error "
        f"{np.max(np.abs(direct - exact[finite])):.2e}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generate", action="store_true", help="regenerate the plotting mesh and data"
    )
    if parser.parse_args().generate:
        generate()
    check()
