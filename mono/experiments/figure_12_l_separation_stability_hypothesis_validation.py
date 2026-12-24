"""Verify exact-order hypotheses on the same 500 well-separated trials."""
import numpy as np
from ..core.spectral import band_constants
from ..core.io import save_bundle
from ..core.model import FourierSpikeModel
from ..core.sampling import sample_spikes_with_exact_minimum_separation,sample_amplitudes,normalized_noise
from ..core.initialization import least_squares_amplitudes
from .figure_12_l_separation_stability import _weighted_error


def generate(path, *, force=False):
    T=731
    model=FourierSpikeModel(T,T,"gaussian",{"sigma":.1})
    E,_,rho=band_constants(1,.1)
    zeta,delta=.15,.03
    q=delta*np.sqrt(E[2]/E[1])
    t=rho/(2*T)
    rng=np.random.default_rng(123)
    checks=[]
    for ratio in (2.25,3,4,5,6):
        D=ratio*rho
        eps=rho/(2*(D-2*delta))
        alpha=(zeta+np.array([q*np.sqrt((1+eps)/(1-eps)),(eps+q*(1+eps))/(1-eps),(eps+t+q*(1+eps))/(1-t)]))/(1-zeta)
        beta=np.array([1/np.sqrt(1-eps),np.sqrt(1+eps)/(1-eps),np.sqrt(1+eps)/(1-t)])/(1-zeta)
        for _ in range(100):
            truth=sample_spikes_with_exact_minimum_separation(5,T,D,rng)
            a=sample_amplitudes(5,rng,unit_modulus=True)
            clean=model.forward(truth,a)
            x=truth+rng.uniform(-.001,.001,5)
            a0=least_squares_amplitudes(model,clean,x,rcond=1e-12)
            noise=normalized_noise(clean,60,rng)
            an=least_squares_amplitudes(model,clean+noise,truth,rcond=1e-12)
            R=min(abs(a))*np.sqrt(T)*min(delta*np.sqrt(E[1]),zeta*np.sqrt(E[0]))
            init=max(_weighted_error(model,E,a0,x,a,truth),_weighted_error(model,E,an,truth,a,truth))/R
            checks.append([init,*((beta*np.linalg.norm(noise))/((1-alpha)*R))])
            assert D>2*rho and delta<min(D/4,(D-2*rho)/2) and np.all(alpha<1)
    values=np.asarray(checks)
    assert np.all((values>=0)&(values<1))
    return save_bundle(path,{"ratios":values},dict(seed=123,delta=delta,zeta=zeta,trials=500,columns=["maximum initial error / R","Full noise ratio","BlockDiag noise ratio","Diagonal noise ratio"]),force=force)
