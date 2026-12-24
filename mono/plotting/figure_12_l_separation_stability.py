import numpy as np
import matplotlib.pyplot as plt
from ..core.io import load_bundle
from ._shared import save_figure

def plot(base, wide, dest):
    fig, axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for row, path in enumerate([base,wide]):
        a,m=load_bundle(path)
        x=a["separation_ratio"]
        for j,key in enumerate(["iterations_to_target","noise_displacement"]):
            ax=axes[row,j]
            for k,method in enumerate(m["methods"]):
                lo,mid,hi=np.nanquantile(a[key][k],[.25,.5,.75],axis=1)
                ax.plot(x,mid,marker=("o","s","^")[k],label=method)
                ax.fill_between(x,lo,hi,alpha=.15)
            ax.set(xlabel=r"$\Delta/\rho$",ylabel=("Iterations to target" if j==0 else "Normalized displacement"),title=f"N = T = {m['N']}")
            if j:
                ax.axhline(np.sqrt(3*m["r"]/(2*m["N"])),color="black",linestyle=":",label="RMS reference")
            ax.legend(fontsize=8)
    return save_figure(fig,dest)
