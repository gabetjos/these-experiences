from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from ..core.algorithms import pgd_step
from ..core.initialization import least_squares_amplitudes
from ..core.io import save_bundle
from ..core.metrics import s_error
from ..core.safe import initial_margin
from ..core.sampling import draw_problem
from ..core.spectral import band_constants
from ._shared import profile_value

CONFIGURATIONS = ((5, 257), (10, 557), (15, 857))
METHODS = ('Full', 'BlockDiag', 'Diag')
PRECONDITIONERS = ('full', 'block', 'diag')
SETTINGS = tuple((method, safe) for method in PRECONDITIONERS for safe in (False, True))


def _solve(model, y, tau0, a0, truth, a_true, method, safe, scales):
    start = perf_counter_ns()
    tau, a = tau0.copy(), a0.copy()
    margin = initial_margin(tau, model.T, model.band_rho) if safe else 0.0
    for k in range(1501):
        error = s_error(a, tau, a_true, truth, amplitude_scale=scales[0], delay_scale=scales[1])
        if error <= 1e-10 or not np.isfinite(error) or k == 1500:
            break
        tau, a = pgd_step(model, y, tau, a, preconditioner=method, safe_margin=margin,
                          solver='solve', implementation='efficient', real_tau_gradient=False)
    elapsed = (perf_counter_ns() - start) / 1e6
    return elapsed, k, error, int(error <= 1e-10)


def generate(path: Path, *, profile='these', force=False):
    trials = int(profile_value(profile, 400, 2))
    shape = (len(CONFIGURATIONS), len(METHODS), 2, trials)
    arrays = {key: np.empty(shape, dtype=dtype) for key, dtype in
              (('time_ms', float), ('iterations', int), ('final_s_error', float), ('success', int))}
    order_rng = np.random.default_rng(42)
    for c, (r, N) in enumerate(CONFIGURATIONS):
        master = np.random.default_rng(20250930)
        energy, _, _ = band_constants(1.0, 1.0)
        scales = np.sqrt(N * energy[:2])
        # One unrecorded warm-up per configuration.
        for trial in range(trials + 1):
            rng = (np.random.default_rng(int(master.integers(0, 10**9))) if trial
                   else np.random.default_rng(7))
            model, truth, a_true = draw_problem(count=r, N=N, T=float(N), psf='gaussian',
                psf_params={'sigma': 1.0}, minimum_separation=2.0, rng=rng)
            y = model.forward(truth, a_true)
            tau0 = truth + rng.uniform(-0.1, 0.1, size=r)
            a0 = least_squares_amplitudes(model, y, tau0)
            _ = model.band_rho
            for i in order_rng.permutation(len(SETTINGS)):
                method, safe = SETTINGS[i]
                try:
                    values = _solve(model, y, tau0, a0, truth, a_true, method, safe, scales)
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    values = (np.nan, 1500, np.nan, 0)
                if trial:
                    idx = (c, PRECONDITIONERS.index(method), int(safe), trial-1)
                    for key, value in zip(arrays, values):
                        arrays[key][idx] = value
    cpu = platform.processor() or platform.machine()
    if Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), cpu)
    metadata = dict(tables=[4, 5], configurations=[dict(r=r, N=N, T=N) for r, N in CONFIGURATIONS],
        methods=list(METHODS), preconditioners=list(PRECONDITIONERS), safeguard_settings=[False, True],
        array_axes=['configuration', 'method', 'safeguard', 'trial'], trials_per_configuration=trials,
        seed=20250930, execution_order_seed=42, warmup_seed=7, gaussian_sigma=1., minimum_separation=2.,
        initial_tau_offset=.1, tolerance=1e-10, maximum_iterations=1500,
        metric='S-weighted Euclidean error in the real lift', timer='time.perf_counter_ns',
        cpu=cpu, profile=profile, python=platform.python_version(), numpy=np.__version__)
    return save_bundle(path, arrays, metadata, force=force)
