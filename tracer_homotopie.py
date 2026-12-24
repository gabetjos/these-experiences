"""Cartes et courbes du chapitre III.3."""
import numpy as np
import matplotlib.pyplot as plt

def seuil(p,snr):
    p=np.maximum.accumulate(p)
    if p[-1]<.8:
        return np.nan
    i=np.argmax(p>=.8)
    if i==0:
        return snr[0]
    return np.interp(.8,p[i-1:i+1],snr[i-1:i+1])

def tracer():
    c=np.load('cartes.npz')
    x,s,z=c['sep'],c['snr'],c['essais']
    p=(z[...,:5]<.003**2).mean(axis=2)
    seuils=np.apply_along_axis(seuil,1,p,s)
    np.savetxt('seuils.csv',np.c_[x,seuils],delimiter=',',header='separation,uniforme,MUSIC,direct,initialisationBF,homotopie',comments='')
    print('Lignes initiales et coût relatif',z[...,5:].mean((0,1,2)))
    noms=['VarPro uniforme','MUSIC final','VarPro direct','Init. BF','Homotopie']
    fig,axes=plt.subplots(2,2,figsize=(8,5.4),sharex=True,sharey=True,layout='constrained')
    for ax,k in zip(axes.flat,[0,1,2,4]):
        im=ax.pcolormesh(x,s,p[:,:,k].T,vmin=0,vmax=1)
        ax.plot(x,seuils[:,k],color='white',linewidth=1.5)
        ax.set_title(noms[k])
    fig.supxlabel('Séparation normalisée')
    fig.supylabel('SNR (dB)')
    fig.colorbar(im,ax=axes,label='Fréquence de succès')
    fig.savefig('homotopy_phase_transition_heatmaps.pdf')
    fig,ax=plt.subplots(figsize=(6,3),layout='constrained')
    for k in [0,2,3,4]:
        ax.plot(x,seuils[:,k],'.-',label=noms[k])
    ax.set(xlabel='Séparation normalisée',ylabel='SNR à 80 % (dB)')
    ax.legend(fontsize=8)
    ax.grid(alpha=.25)
    fig.savefig('homotopy_transition_curves.pdf')
    for titre,cles,sous in [('vs_snr',['uniforme','compensee'],['Densité uniforme','Densité compensée']),
                             ('snapshots',['20','200'],['L = 20','L = 200']),
                             ('psf',['Cauchy','Laplace'],['PSF de Cauchy','PSF de Laplace'])]:
        fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True,layout='constrained')
        for ax,cle,t in zip(axes,cles,sous):
            a=np.load(cle+'.npz')
            rmse=np.sqrt(a['essais'].mean(axis=1))
            for courbe,nom,style in zip(rmse.T,['MUSIC','Direct','Homotopie','BCR'],['o-','s-','^-','k--']):
                ax.semilogy(a['snr'],courbe,style,label=nom,ms=4)
            ax.set(title=t,xlabel='SNR (dB)')
            ax.grid(alpha=.25)
        axes[0].set_ylabel('RMSE de localisation')
        axes[1].legend(fontsize=8)
        fig.savefig('homotopy_rmse_'+titre+'.pdf')

if __name__=='__main__':
    tracer()
