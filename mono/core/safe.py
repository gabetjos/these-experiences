"""Adaptive separation safeguard on the real lift of the torus (Algorithm 1)."""
from fractions import Fraction

import numpy as np


def separation(tau, period):
    if len(tau) < 2:
        return period
    nodes = np.sort(np.remainder(tau, period))
    return min(nodes[0] + period - nodes[-1], np.min(np.diff(nodes)))


def initial_margin(tau, period, rho):
    d = separation(tau, period)
    return 2 * rho if len(tau) == 1 or d >= 4 * rho else d / (2 * len(tau))


def correct(tau, amp, period, margin):
    """Project in amplitude priority order; choose the smallest real minimizer.

    Rational arithmetic resolves boundary comparisons and ties exactly for the
    supplied floating-point locations and margin. Only the returned locations
    are rounded to the working floating-point format.
    """
    tau = np.asarray(tau, dtype=float)
    if margin == 0 or len(tau) < 2:
        return tau
    # The guard is only a fast-path error bound, not a separation relaxation.
    scale = max(float(period), float(np.max(np.abs(tau))))
    if separation(tau, period) > margin + 16 * np.finfo(float).eps * scale:
        return tau
    T = Fraction(float(period))
    s = Fraction(float(margin))
    accepted = []
    result = tau.copy()
    for j in np.argsort(-np.abs(amp), kind="stable"):
        proposal = Fraction(float(tau[j]))
        x = proposal % T
        if accepted and any(min((x-a) % T, (a-x) % T) < s for a in accepted):
            nodes = sorted(accepted)
            ends = nodes[1:] + [nodes[0]+T]
            candidates = []
            for left, right in zip(nodes, ends):
                if right-left >= 2*s:
                    for endpoint in (left+s, right-s):
                        k = (proposal-endpoint) // T
                        candidates.extend((endpoint+k*T, endpoint+(k+1)*T))
            if not candidates:
                raise ValueError("No admissible torus gap")
            proposal = min(candidates, key=lambda t: (abs(t-proposal), t))
            x = proposal % T
            result[j] = float(proposal)
        accepted.append(x)
    return result
