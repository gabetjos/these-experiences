"""Continuation fréquentielle du chapitre III.3, sur une acquisition unique."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from multi import adj, erreur

bandes=[3.5,4.75,6.25,8.,10.]
budgets=[3,6,9,15,27]
def gain(f,psf):
    if psf=='Cauchy':
        return np.exp(-2*np.pi**2*.02**2*10*abs(f))
    if psf=='Laplace':
        return 1/(1+np.expm1(2*np.pi**2*.02**2*100)*(f/10)**2)
    return np.exp(-2*np.pi**2*.02**2*f**2)

def frequences(u,psf,comp):
    if not comp:
        return 20*u-10
    f=np.linspace(-10,10,50001)
    c=cumulative_trapezoid(gain(f,psf)**-2,f,initial=0)
    return np.interp(u,c/c[-1],f)

def atomes(w,g,t):
    return g*np.exp(w*t[...,None,:])

def music(w,g,y):
    # La grille contient les deux extrémités de l'intervalle de recherche.
    x=np.linspace(0,1,501)
    if y.shape[-1]<=128:
        V=np.linalg.eigh(adj(y)@y)[1][:,:,-2:]
        Q=y@V
        Q/=np.linalg.norm(Q,axis=1,keepdims=True)
    else:
        Q=np.linalg.eigh(y@adj(y))[1][:,:,-2:]
    p=np.sum(abs(adj(Q)@atomes(w,g,x))**2,axis=1)
    pics=(p>=np.pad(p[:,:-1],((0,0),(1,0))))&(p>=np.pad(p[:,1:],((0,0),(0,1))))
    return x[np.argsort(np.where(pics,p,-np.inf))[:,-2:]]

def raffiner(w,g,y,t,hom):
    t=t.copy()
    for b,n in zip(bandes,budgets) if hom else [(10.,60)]:
        masque=abs(w.imag)<=2*np.pi*b
        if np.any(masque.sum(axis=1)<=2):
            raise ValueError('Sous-bande trop étroite')
        h=g*masque
        for k in range(n):
            F=atomes(w,h,t)
            D=w*F
            B=np.linalg.pinv(F)
            A=B@y
            R=D-F@(B@D)
            V=A@adj(A)
            H=((adj(R)@R)*V.swapaxes(-1,-2)).real
            grad=(np.conj(R)*(y@adj(A))).sum(1).real
            # Pas de Gauss-Newton projeté, limité à un quart de l'inverse de la demi-bande.
            pas=(np.linalg.pinv(H)@grad[...,None])[...,0]
            t=np.clip(t+np.clip(pas,-.25/b,.25/b),0,1)
    return t

def essai(generateurs,sep,snr,L,psf,comp,controle):
    def tirage(r):
        def normal(n):
            return (r.standard_normal(n)+1j*r.standard_normal(n))/np.sqrt(2)
        return r.random(128),normal((2,L)),normal((128,L))
    u,A,Z=map(np.stack,zip(*(tirage(r) for r in generateurs)))
    f=frequences(u,psf,comp)[...,None]
    g=gain(f,psf)
    w=-2j*np.pi*f
    vrai=.5+np.array([-1,1])*sep/40
    F=atomes(w,g,vrai)
    signal=F@A
    var=np.mean(abs(signal)**2,axis=(1,2))*10.**(-snr/10)
    y=signal+np.sqrt(var)[:,None,None]*Z
    debut=music(w,g,y)
    direct=raffiner(w,g,y,debut,False)
    if controle and not comp:
        return erreur(direct,vrai)[:,1]
    suite=raffiner(w,g,y,debut,True)
    eq=lambda t:erreur(t,vrai)[:,1]
    if controle:
        m=abs(f)<=3.5
        bf=raffiner(w,g,y,music(w,g*m,y*m),False)
        cout=np.column_stack([(abs(f[:,:,0])<=b).sum(1) for b in bandes])
        return np.c_[eq(debut),eq(direct),eq(bf),eq(suite),cout[:,0],cout@budgets/(60*128)]
    D=w*F
    R=D-F@(np.linalg.pinv(F)@D)
    info=((adj(R)@R)*(A@adj(A)).swapaxes(-1,-2)).real
    bcr=np.trace(np.linalg.inv(info),axis1=1,axis2=2)*var/4
    return np.c_[eq(debut),eq(direct),eq(suite),bcr]

def campagne():
    x=np.linspace(.2,1.8,13)
    snr=np.arange(-12,19,3)
    z=np.empty((len(x),len(snr),40,7))
    for i,d in enumerate(x):
        for j,s in enumerate(snr):
            def lot(comp):
                return essai([np.random.default_rng([20261206,i,j,k]) for k in range(40)],d,s,20,'Gauss',comp,True)
            z[i,j]=np.c_[lot(False),lot(True)]
        print('Séparation',d,flush=True)
    np.savez('cartes.npz',sep=x,snr=snr,essais=z)
    for nom,L,psf,comp in [('uniforme',20,'Gauss',False),('compensee',20,'Gauss',True),
                           ('20',20,'Gauss',True),('200',200,'Gauss',True),
                           ('Cauchy',20,'Cauchy',True),('Laplace',20,'Laplace',True)]:
        principal=nom in ('uniforme','compensee')
        racine=20261207 if principal else 20261208
        grille=np.arange(-9,15.1,1.5) if principal else np.arange(-9,13,3)
        if L==200:
            grille=np.r_[-12,-10,np.arange(-9,4),6,12]
        valeurs=[]
        for i,s in enumerate(grille):
            r=[np.random.default_rng([racine,i,k]) for k in range(80)]
            valeurs.append(essai(r,.6,s,L,psf,comp,False))
        np.savez(nom+'.npz',snr=grille,essais=valeurs)
        print(nom,flush=True)

def conditionnement():
    u=np.random.default_rng(20261209).random((80,128,1))
    with open('conditionnement.csv','w') as fichier:
        print('psf,r,plan,q25,mediane,q75',file=fichier)
        for psf in ['Gauss','Cauchy','Laplace']:
            for r in [2,5,10]:
                for comp in [False,True]:
                    f=frequences(u,psf,comp)
                    F=atomes(-2j*np.pi*f,gain(f,psf),.03*np.arange(r))
                    print(psf,r,'compensé' if comp else 'uniforme',*np.percentile(np.linalg.cond(F),[25,50,75]),sep=',',file=fichier)

if __name__=='__main__':
    conditionnement()
    campagne()
    from tracer_homotopie import tracer
    tracer()
