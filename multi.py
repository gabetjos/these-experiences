"""Initialisation ESPRIT et descente par blocs du chapitre II.4."""
import numpy as np
import matplotlib.pyplot as plt

def adj(x):
    return x.conj().swapaxes(-1,-2)

def erreur(t, cible):
    d = abs((t[:, :, None]-cible+.5)%1-.5)
    comb = np.stack((d[:,[0,1],[0,1]],d[:,[1,0],[0,1]]),axis=1)
    return np.stack((comb.max(2).min(1), (comb**2).mean(2).min(1)),axis=1)

def cellule(rng, n, largeur=.08, snr=10, L=100, sep=2):
    f=np.arange(-16,17)
    g=np.exp(-2*np.pi**2*largeur**2*f**2)
    w=-2j*np.pi*f[:,None]
    energie=np.sum(abs(w[:,0]*g)**2)
    cible=np.array([.2,.2+sep/33])
    def phi(t):
        return g[:,None]*np.exp(w*t[...,None,:])
    def bruit(forme):
        return (rng.normal(size=forme)+1j*rng.normal(size=forme))/np.sqrt(2)
    var=2*(g@g)/33*10.**(-snr/10)
    V=phi(cible)
    D=w*V
    H=adj(D)@(D-V@np.linalg.pinv(V)@D)
    lots=[]
    for i in range(0,n,60):
        b=min(n-i,60)
        A=bruit((b,2,L))
        Y=V@A+np.sqrt(var)*bruit((b,33,L))
        info=2/var*(H*(A@adj(A)).swapaxes(-1,-2)).real
        crb=np.trace(np.linalg.inv(info),axis1=1,axis2=2)/2
        C=Y@adj(Y)/L
        U=np.linalg.eigh(C)[1][:,:,-2:]
        P=np.linalg.pinv(U[:,:-1])@((g[:-1]/g[1:])[:,None]*U[:,1:])
        t=(-np.angle(np.linalg.eigvals(P))/(2*np.pi))%1
        debut=erreur(t,cible)
        actifs=np.arange(b)
        it=np.zeros(b,int)
        for k in range(800):
            F=phi(t[actifs])
            B=np.linalg.pinv(F)
            M=C[actifs]@adj(B)
            Q=B@M
            # Pour deux sources, la somme des deux valeurs propres est la trace.
            grad=(np.conj(w*F)*(F@Q-M)).sum(1).real
            pas=2*grad/(energie*np.trace(Q,axis1=1,axis2=2).real[:,None])
            t[actifs]=(t[actifs]-pas)%1
            it[actifs]+=1
            actifs=actifs[np.linalg.norm(pas,axis=1)>=3e-12]
            if not len(actifs):
                break
        lots.append(np.c_[debut,erreur(t,cible),crb,it])
    return np.concatenate(lots)

def campagne():
    rng=np.random.default_rng(20261224)
    bootstrap=np.random.default_rng(20261225)
    for nom,x,n in [('largeur',np.linspace(.018,.086,13),150),
                    ('snr',[0,5,10,15,20,30,40,50,60,70,80],300),
                    ('L',[10,20,50,100,200,500,1000],1200)]:
        mesures=np.array([cellule(rng,n,**{nom:v,**({'snr':20} if nom=='L' else {})}) for v in x])
        np.savez(nom+'.npz',x=x,mesures=mesures)
        m=mesures.mean(1)
        for v,a,brut in zip(x,m,mesures):
            ix=bootstrap.integers(n,size=(3000,n))
            ratio=np.sqrt(brut[ix,3].sum(1)/brut[ix,4].sum(1))
            print(nom,v,*a[[0,2]],*np.sqrt(a[[1,3,4]]),np.sqrt(a[3]/a[4]),
                  *np.quantile(ratio,[.025,.975]),sum(brut[:,5]==800),flush=True)
    s=np.arange(-5,31,5)
    d=np.arange(.75,3.01,.25)
    z=np.array([[cellule(rng,30,snr=v,sep=u) for u in d] for v in s])
    np.savez('phase.npz',snr=s,sep=d,mesures=z)
    print('Succès par SNR', (z[:,:,:,[0,2]]<=.00125).sum((1,2)), 'plafond', (z[:,:,:,5]==800).sum())

def tracer():
    for nom,fichier,axe in [('largeur','psf','Largeur gaussienne'),('snr','snr','SNR (dB)'),('L','snapshots','Nombre de snapshots')]:
        donnees=np.load(nom+'.npz')
        x=donnees['x']
        m=donnees['mesures'].mean(1)
        fig,axes=plt.subplots(1,2 if nom=='snr' else 1,figsize=(10 if nom=='snr' else 6,3.8),layout='constrained')
        for ax in np.atleast_1d(axes):
            rmse=nom=='L' or (nom=='snr' and ax is axes[1])
            for i,leg,style in [(0,'ESPRIT modifié','o-'),(2,'ESPRIT et descente par blocs','s-')]:
                ax.semilogy(x,np.sqrt(m[:,i+1]) if rmse else m[:,i],style,label=leg)
            if rmse:
                ax.semilogy(x,np.sqrt(m[:,4]),'k--',label='CRB')
            if nom=='L':
                ax.set_xscale('log')
            ax.set(xlabel=axe,ylabel='RMSE des positions' if rmse else 'Distance maximale moyenne')
            ax.legend(fontsize=8)
            ax.grid(alpha=.25)
        fig.savefig('multi_error_'+fichier+'.pdf')
    p=np.load('phase.npz')
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,k,titre in zip(axes,[0,2],['ESPRIT modifié','ESPRIT et descente par blocs']):
        im=ax.pcolormesh(p['sep'],p['snr'],(p['mesures'][...,k]<=.00125).mean(-1),vmin=0,vmax=1)
        ax.set(xlabel=r'$N\Delta$',ylabel='SNR (dB)',title=titre)
    fig.colorbar(im,ax=axes,label='Fréquence de succès')
    fig.savefig('multi_phase_transition.pdf')

if __name__=='__main__':
    campagne()
    tracer()
