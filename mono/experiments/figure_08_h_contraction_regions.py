import numpy as np
from ..core.io import save_bundle
from ..core.spectral import band_constants


def generate(path, *, profile="these", force=False):
    N, T = 511, 65
    bandwidth = N / T
    sigma_f = (N - 1) / (6*T)
    spectra = [band_constants(bandwidth, sigma) for sigma in (0., 1/(2*np.pi*sigma_f))]
    Delta = 8 * max(item[2] for item in spectra)
    zeta = np.linspace(0, .51, 300 if profile == "these" else 41)
    delta = np.linspace(0, .11, len(zeta))
    z, d = np.meshgrid(zeta, delta)
    alpha = []
    for E, _, rho in spectra:
        t = rho/(2*T)
        q = d*np.sqrt(E[2]/E[1])
        eps = rho/(2*(Delta-2*d))
        terms = [1/12+5*q/3, q*np.sqrt((1+eps)/(1-eps)),
                 5/12+5*q/3, (eps+q*(1+eps))/(1-eps),
                 (.25+t+1.25*q)/(1-t), (eps+t+q*(1+eps))/(1-t)]
        group = []
        for i, term in enumerate(terms):
            bound = (z+term)/(1-z)
            valid = (d<Delta/4)&(2*d<Delta-2*rho)&(bound<1)
            if i%2 == 0:
                valid &= Delta >= 4*rho+2*d
            group.append(np.where(valid, bound, np.nan))
        alpha.append(group)
    return save_bundle(path, dict(zeta=zeta,delta=delta,alpha=np.array(alpha),
                       energy=np.array([s[0] for s in spectra]),rho_values=np.array([s[1] for s in spectra])),
                       dict(N=N,T=T,Delta=Delta,sigma_f=sigma_f,profile=profile),force=force)
