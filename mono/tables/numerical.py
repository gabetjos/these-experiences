import csv
import re
import numpy as np
from ..core.io import load_bundle


def render(number, data, destination):
    arrays, meta = load_bundle(data[0])
    text = r'\midrule\bottomrule'
    rows = []
    if number in (4, 5):
        text, header, rows = runtime_rows(number, arrays, meta, text)
    else:
        for method, pair in zip(['Full', 'BlockDiag', 'Diagonal'], arrays['error'], strict=True):
            rows.append([method, *pair.max(axis=1), *pair[:, -1]])
        header = ['method', 'max_pgd', 'max_safe', 'final_pgd', 'final_safe']
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n'); writer.writerow(header); writer.writerows(rows)


def runtime_rows(number, arrays, meta, text):
    """Summarize paired trial data without excluding failed observations."""
    times, counts = arrays['time_ms'], arrays['iterations']
    if not arrays['success'].all() or not np.isfinite(times).all() or not (times > 0).all() or not (counts > 0).all():
        raise ValueError('Runtime summary requires finite, positive timings and successful nonzero iteration counts for every trial; inspect the raw results.')
    if times.shape != counts.shape or times.shape != arrays['success'].shape:
        raise ValueError('Inconsistent paired runtime data shapes.')
    def quantiles(x):
        return np.quantile(x, [.5, .25, .75])
    def fmt(values, kind):
        def f(x):
            if kind == 'count':
                return f'{x:g}'
            if kind == 'percent':
                return ('+' if x > 0 else '') + f'{x:.1f}'
            return f'{x:.2f}'
        return '$' + f(values[0]) + r'\,[ ' + f(values[1]) + ', ' + f(values[2]) + ']$'
    names = ('runtime_ms', 'iterations', 'time_per_iteration_ms') if number == 4 else ('pgd_only_ms', 'pgd_safe_ms', 'relative_change_percent')
    header = ['r', 'N', 'method'] + [f'{name}_{q}' for name in names for q in ('median', 'q25', 'q75')]
    rows, lines = [], []
    for c, config in enumerate(meta['configurations']):
        if c:
            lines.append(r'\midrule')
        for m, method in enumerate(meta['methods']):
            baseline, safe = times[c, m]
            k = counts[c, m, 1]
            if number == 4:
                values, kinds = (safe, k, safe/k), ('time', 'count', 'time')
            else:
                values, kinds = (baseline, safe, 100*(safe/baseline-1)), ('time', 'time', 'percent')
            qs = [quantiles(x) for x in values]
            r, N = config['r'], config['N']
            rows.append([r, N, method, *(v for q in qs for v in q)])
            lines.append(' & '.join([f'$({r},{N})$' if m == 0 else '', method,
                         *(fmt(q, kind) for q, kind in zip(qs, kinds))]) + r' \\')
    # The first midrule follows the header; the bottomrule ends the numerical rows.
    start = text.index(r'\midrule') + len(r'\midrule')
    end = text.index(r'\bottomrule', start)
    text = text[:start] + '\n' + '\n'.join(lines) + '\n' + text[end:]
    text = re.sub(r'over \d+ trials per configuration', f"over {meta['trials_per_configuration']} trials per configuration", text)
    return text, header, rows
