"""Deterministic minimum-norm residual construction for the four-spike stress test."""
import numpy as np
from ..core.model import FourierSpikeModel
from ..core.io import save_bundle
from ..core.algorithms import pgd_step
from ..core.safe import initial_margin
from ..core.metrics import s_error


def generate(path, *, force=False):
    model=FourierSpikeModel(N=513,T=65)
    tau=np.array([3.,35.,19.,51.])
    amp=np.array([1.,.7,6e-6,6e-6],complex)
    ref=np.array([1.,.7,0.,0.])
    J=np.column_stack(model.jacobian_blocks(tau,amp))
    H=J.conj().T@J
    target=np.array([0.,0.,0.,0.,0.,0.,16.,16.])
    methods=["full","block","diag"]
    clean=model.forward(tau,ref)
    errors=np.empty((3,2,31))
    noises=[]
    first_steps=[]
    for i,method in enumerate(methods):
        M=H.copy()
        if method=="block":
            M[:4,4:]=0
            M[4:,:4]=0
        if method=="diag":
            M=np.diag(np.diag(M))
        residual=J@np.linalg.solve(H,M@target)
        noise=model.forward(tau,amp)-clean-residual
        noises.append(noise)
        for safe in (False,True):
            x,a=tau.copy(),amp.copy()
            margin=initial_margin(x,model.T,model.band_rho) if safe else 0.
            for k in range(31):
                errors[i,int(safe),k]=s_error(a,x,ref,tau,T=model.T,amplitude_scale=np.sqrt(model.T*model.Eg),delay_scale=np.sqrt(model.T*model.Eg1))
                if k==1:
                    first_steps.append(x.copy())
                if k<30:
                    x,a=pgd_step(model,clean+noise,x,a,preconditioner=method,safe_margin=margin)
    return save_bundle(path,dict(noise=np.array(noises),error=errors,first_step=np.array(first_steps)),dict(methods=methods,N=model.N,T=model.T,iterations=30),force=force)
