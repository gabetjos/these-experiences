"""Joseph Gabet, thèse, figure II.6.4.
Grille et métrique du chapitre II.6. Les deux parties utilisent
chacune la graine 12345. Les tableaux de sortie conservent les essais individuels.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

truth = np.array([.5, .5, -.5, 2.5])
omega = 2*np.pi*np.arange(-32,33)/65
g = np.exp(-omega**2/2)
K = g @ g
q = (omega*g) @ (omega*g)
scale = np.array([2.,2.,np.sqrt(q/K),np.sqrt(q/K)])
seed = 12345

def samples(rng,n):
    labels = rng.choice(2,size=n,p=truth[:2])
    x = np.empty(n)
    for i in [0,1]:
        mask = labels == i
        x[mask] = rng.normal(truth[i+2],1,size=mask.sum())
    return x

def concentration():
    rng = np.random.default_rng(seed)
    starts = np.array([100,300,1000,2000,3000,5000,8000,12000])
    eps, p, trials = .15,.9,200
    threshold = int(np.ceil(4/eps**2*np.log(2*64/(1-p))))
    # Le découpage conserve l'ordre des tirages. Le maximum
    # porte sur CHAQUE entier de m0 à 20 000, y compris les bornes.
    blocks = np.unique(np.r_[np.rint(np.geomspace(100,20000,90)),starts,threshold]).astype(int)
    # Symétrie hermitienne de la FCE et erreur nulle à la fréquence zéro.
    w = omega[33:]
    expected = np.cos(1.5*w)*np.exp(-1j*w-w**2/2)
    total = np.zeros((trials,len(w)),complex)
    maxima = np.zeros((len(starts),trials))
    prev = 0
    for end in blocks:
        x = samples(rng,trials*(end-prev)).reshape(trials,-1)
        for offset in range(0,x.shape[1],64):
            chunk = x[:,offset:offset+64]
            ns = prev+offset+1+np.arange(chunk.shape[1])
            z = np.cumsum(np.exp(-1j*chunk[:,:,None]*w),axis=1)+total[:,None,:]
            total = z[:,-1].copy()
            errors = abs(z/ns[None,:,None]-expected).max(axis=2)
            for i,m in enumerate(starts):
                if ns[-1]>=m:
                    maxima[i] = np.maximum(maxima[i],errors[:,ns>=m].max(axis=1))
        prev = end
    counts = (maxima<eps).sum(axis=1)
    print('Seuil',threshold,'Succès',counts,flush=True)
    np.savez('concentration.npz',m0=starts,maxima=maxima,successes=counts)
    freq = counts/trials
    z = 1.959963984540054
    center = (freq+z*z/(2*trials))/(1+z*z/trials)
    half = z*np.sqrt(freq*(1-freq)/trials+z*z/(4*trials**2))/(1+z*z/trials)
    return starts,freq,np.maximum(0,[freq-center+half,center+half-freq]),threshold

def online():
    rng = np.random.default_rng(seed)
    curves = {}
    for m in [50,200,1000,5000]:
        batches,initial,sums = [],[],[]
        for _ in range(10):
            sums.append(np.exp(-1j*np.outer(samples(rng,m),omega)).sum(0))
            e = rng.uniform(-.3,.3,4)
            i = rng.integers(0,4)
            e[i] = .3*rng.choice([-1.,1.])
            initial.append(truth+e/scale)
            batches.append(samples(rng,10000-m))
        y,b,x = map(np.array,(sums,initial,batches))
        idx = np.unique(np.rint(np.geomspace(m,10000,40)).astype(int))
        errors = []
        for j in range(m,10001):
            if j in idx:
                errors.append(np.max(abs(b-truth)*scale,axis=1))
            if j==10000:
                break
            y += np.exp(-1j*x[:,j-m,None]*omega)
            V = g*np.exp(-1j*b[:,2:,None]*omega)
            dV = -1j*omega*V*b[:,:2,None]
            res = (b[:,:2,None]*V).sum(1)-y/(j+1)
            grad = np.einsum('ijk,ik->ij',np.concatenate((V,dV),1).conj(),res).real
            b -= grad/np.column_stack([np.full((10,2),K),q*b[:,:2]**2])
        errors = np.array(errors)
        np.testing.assert_allclose(errors[0],.3,atol=1e-14,rtol=0)
        assert np.isfinite(errors).all()
        print(m,np.median(errors[-1]),flush=True)
        curves[m] = (idx,errors)
        np.savez(f'pgd_{m}.npz',m=idx,errors=errors)
    return curves

def panels(left,curves):
    plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'dejavuserif',
                         'font.size':9,'pdf.fonttype':42,'axes.linewidth':.6})
    def panel():
        fig,ax = plt.subplots(figsize=(2.88,2.4))
        fig.subplots_adjust(left=.215,right=.962,bottom=.228,top=.964)
        ax.set_xscale('log')
        ax.set_axisbelow(True)
        ax.grid(True,which='major',color='#d6dbe0',lw=.55)
        ax.grid(True,which='minor',color='#e5e8eb',lw=.35,ls=':')
        ax.tick_params(which='both',length=2,pad=2)
        return fig,ax
    fig,ax = panel()
    m,y,err,t = left
    ax.set(xlim=(78,15800),ylim=(-.02,1.04),xlabel=r'Taille initiale $m_0$',ylabel='Fréquence de succès')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,i:('%g'%v).replace('.',',')))
    ax.axhline(.9,ls='--',color='#343434',lw=.85,label=r'$p=0{,}9$')
    ax.axvline(t,ls='-.',color='#ad3e28',lw=1,label=r'Seuil $1\,272$')
    ax.errorbar(m,y,yerr=err,fmt='o-',ms=3,lw=.95,capsize=2,color='#1264a2')
    ax.legend(loc='lower left',fontsize=8,framealpha=.97,handlelength=1.7)
    fig.savefig('empirical_concentration_threshold.pdf')
    plt.close(fig)
    fig,ax = panel()
    ax.set_yscale('log')
    ax.set(xlim=(40,14000),xlabel=r"Nombre d’observations $m$",ylabel='Erreur pondérée')
    for (m,(x,e)),c,ls in zip(curves.items(),['#1264a2','#ca6100','#168057','#a93059'],['-','--','-.',':']):
        low,med,high=np.quantile(e,[.1,.5,.9],axis=1)
        ax.fill_between(x,low,high,color=c,alpha=.12,lw=0)
        ax.plot(x,med,ls=ls,color=c,lw=.95,marker='o',ms=1.65,label=rf'$m_0={m}$')
    xx=np.array([50,10000])
    ax.plot(xx,.55*np.sqrt(50/xx),'k--',lw=.8,label=r'$m^{-1/2}$')
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc='lower left',fontsize=7.1,framealpha=.97,handlelength=1.55,
              borderpad=.32,labelspacing=.27,handletextpad=.45)
    fig.savefig('online_error_decay.pdf')
    plt.close(fig)

if __name__=='__main__':
    panels(concentration(),online())
