from pathlib import Path
import numpy as np


def generate(directory=Path("figures")):
    period, count, cutoff = 2., 8, 800
    rng = np.random.default_rng(21)
    u = np.arange(-cutoff, cutoff + 1)
    omega = 2 * np.pi * u / period
    weights = {
        "ideal": np.ones_like(u, dtype=float),
        "rational": 1 / (1 + (u / 250.) ** 8),
        "gaussian": np.exp(-0.5 * (u / 75.) ** 2),
    }
    columns = {}
    ratios = {}
    for name, a in weights.items():
        derivative = a * omega**2
        columns[name] = (np.sqrt(a / a.sum()), -1j * omega * np.sqrt(a / derivative.sum()))
        ratios[name] = max(np.abs(np.diff(b, prepend=0, append=0)).sum() / b.sum()
                           for b in (a, derivative))
    rows = {name: [] for name in weights}
    for delta in np.geomspace(.0005, period / count, 20):
        values = {name: [] for name in weights}
        for _ in range(400):
            slack = period - count * delta
            parts = rng.dirichlet(np.full(count - 1, .05)) * slack if slack else np.zeros(count - 1)
            gaps = rng.permutation(np.r_[delta, delta + parts])
            nodes = np.sort(np.cumsum(np.r_[rng.uniform(0, period), gaps[:-1]]) % period)
            phase = np.exp(1j * 2 * np.pi * np.outer(u, nodes) / period)
            for name, (c0, c1) in columns.items():
                matrix = np.hstack((c0[:, None] * phase, c1[:, None] * phase))
                values[name].append(np.linalg.svd(matrix, compute_uv=False)[-1] ** 2)
        for name in weights:
            margin = 1 - 1.25 * (period / delta - 1) * ratios[name]
            bound = margin if margin > 0 else np.nan
            rows[name].append([delta, *np.percentile(values[name], [25, 50, 75]), bound])
    for name, table in rows.items():
        # Resolve the onset analytically on a separate grid between empirical samples.
        threshold = period / (1 + 1 / (1.25 * ratios[name]))
        offsets = np.geomspace(1e-14, period / count - threshold, 160)
        x = threshold + offsets
        scale = 1 + 1.25 * ratios[name]
        y = scale * offsets / x
        low_y = np.geomspace(1e-25, y[0], 61)[:-1]
        x = np.r_[threshold / (1 - low_y / scale), x]
        y = np.r_[low_y, y]
        np.savetxt(directory / f"bound_{name}.dat", np.column_stack((x, y)),
                   header="Delta bound", comments="")
        np.savetxt(directory / f"confluent_{name}.dat", table,
                   header="Delta q1 median q3 bound", comments="")


if __name__ == "__main__":
    generate()
