"""Trois sources dont deux se rapprochent. Chapitre II.7."""
from itertools import permutations
import numpy as np
import matplotlib.pyplot as plt
from mono.core.model import FourierSpikeModel
from mono.core.algorithms import pgd_step

modele=FourierSpikeModel(65,65,"gaussian",{"sigma":1})
ordres=np.array(list(permutations(range(3))))
methodes={"none":"Sans préconditionneur","full":"Complet","block":"Par blocs","diag":"Diagonal"}

def scene(rng,delta,snr,dynamique=6):
    t=rng.uniform(0,65)
    t2=(t+delta)%65
    while True:
        t3=rng.uniform(0,65)
        if min(abs((t3-np.array([t,t2])+32.5)%65-32.5))>=10:
            break
    tau=np.array([t,t2,t3])
    a=rng.permutation(np.linspace(1.,dynamique,3))*np.exp(2j*np.pi*rng.random(3))
    return tau,mesure(rng,tau,a,snr)

def mesure(rng,t,a,snr):
    y=modele.forward(t,a)
    z=rng.normal(size=65)+1j*rng.normal(size=65)
    return y+np.linalg.norm(y)*10**(-snr/20)*z/np.sqrt(130)

def distance(t,vrai):
    return np.linalg.norm((t[ordres]-vrai+32.5)%65-32.5,axis=1).min()

def matrice(t):
    return modele.g_hat[:,None]*modele.vandermonde(t)

def main():
    rng=np.random.default_rng(20261227)
    grille=np.linspace(.1,.8,15)
    erreurs=np.empty((len(grille),4,60,41))
    for j,d in enumerate(grille):
        for i in range(60):
            vrai,y=scene(rng,d,40)
            init=(vrai+rng.uniform(-.15,.15,3))%65
            amp=np.linalg.lstsq(matrice(init),y,rcond=None)[0]
            for m,nom in enumerate(methodes):
                t,a=init.copy(),amp.copy()
                for k in range(41):
                    erreurs[j,m,i,k]=distance(t,vrai)
                    if k<40:
                        t,a=pgd_step(modele,y,t,a,preconditioner=nom,step_size=.001 if nom=='none' else 1.,solver='pinv')
                        t%=65
        print(d,(erreurs[j].max(-1)>1).sum(1),flush=True)
    assert np.isfinite(erreurs).all()
    np.savez('rapprochement.npz',separation=grille,erreurs=erreurs)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for m,nom in enumerate(methodes.values()):
        q,b,h=np.percentile(erreurs[0,m],[50,25,75],axis=0)
        ax[0].semilogy(q,label=nom)
        ax[0].fill_between(np.arange(41),b,h,alpha=.16)
        ax[1].plot(grille,100*(erreurs[:,m].max(-1)>1).mean(1),'.-',label=nom)
    ax[0].axhline(1,ls=':',color='k')
    ax[0].set(xlabel='Itération',ylabel='Distance quadratique de pairage')
    ax[1].set(xlabel='Séparation des deux sources',ylabel='Emballement (%)')
    for a in ax:
        a.grid(alpha=.2)
        a.legend(fontsize=8)
    fig.savefig('pgd_clustered_stability.pdf')

if __name__=='__main__':
    main()
