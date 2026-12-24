import numpy as np

def plot(path, dest):
    from ..core.io import load_bundle
    from ..plotting._shared import save_figure
    import matplotlib.pyplot as plt
    a, m = load_bundle(path)
    fig, axes = plt.subplots(4,3,figsize=(12,9),layout="constrained",sharex=True,sharey=True)
    for i, ax in enumerate(axes.flat):
        k,j=divmod(i,6)
        val=a["alpha"][k,j]
        panel=ax.contourf(a["zeta"],a["delta"],val,levels=np.linspace(0,1,21))
        ax.contour(a["zeta"],a["delta"],np.isfinite(val).astype(float),levels=[.5],colors="black",linestyles="dashed",linewidths=.8)
        ax.set_title(("Full","BlockDiag","Diagonal")[j//2]+(" ($r > r_\\star$)"," (exact order)")[j%2])
        if i%3==0:
            ax.set_ylabel(("Ideal low-pass","Gaussian")[k]+r"   $\delta$")
        if i>=9:
            ax.set_xlabel(r"$\zeta$")
    fig.colorbar(panel,ax=axes,label=r"Upper bound on $\alpha$")
    return save_figure(fig,dest)
