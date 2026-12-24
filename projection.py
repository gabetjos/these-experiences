"""Projection variable, comparaison de cinq méthodes et supports de taille cent."""
import time
import numpy as np
import matplotlib.pyplot as plt
from rapprochement import modele, distance, scene, mesure, matrice, methodes, pgd_step

def prox(z,p,h):
    """Proximal radial, avec choix de zéro en cas d'égalité."""
    if p==0:
        return z
    r=abs(z)
    if p==1:
        return z*np.maximum(0,1-h/np.maximum(r,1e-100))
    actif=r>1.5*h**(2/3)
    v=r[actif]
    u=2*np.sqrt(v/3)*np.cos(np.arccos(-h/4*(3/v)**1.5)/3)
    a=np.zeros_like(z)
    a[actif]=u**2*z[actif]/v
    return a

def interieur(F,y,a,p,lam):
    if not p:
        return np.linalg.lstsq(F,y,rcond=None)[0]
    H=F.conj().T@F
    h=F.conj().T@y
    if len(a)==100:
        rho=10.
        R=np.linalg.inv(H+rho*np.eye(len(a)))
        u=np.zeros_like(a)
        for k in range(50000):
            v=R@(h+rho*(a-u))
            b=prox(v+u,p,lam/rho)
            u+=v-b
            primal=np.linalg.norm(v-b)/max(1,np.linalg.norm(b))
            dual=rho*np.linalg.norm(a-b)/max(1,rho*np.linalg.norm(u))
            if max(primal,dual)<1e-8:
                return b
            a=b
    else:
        pas=1/np.linalg.eigvalsh(H)[-1]
        for k in range(50000):
            b=prox(a-pas*(H@a-h),p,lam*pas)
            if np.linalg.norm(a-b)<1e-9*max(1,np.linalg.norm(b)):
                return b
            a=b
    raise RuntimeError("Sous-problème en amplitude non convergé")

def derivee(F,y,a,p,lam):
    """Différentiation réelle du système stationnaire sur le support actif."""
    actif=abs(a)>0
    G=F[:,actif]
    c=a[actif]
    D=modele.lambda_diag[:,None]*G
    r=G@c-y
    J=D*c
    B=np.c_[G,1j*G]
    grad=np.zeros(len(a))
    grad[actif]=(J.conj().T@r).real
    if not p or not len(c):
        return grad
    # Hessienne réelle du terme de pénalisation et dérivée croisée.
    v=np.r_[c.real,c.imag]
    R=np.r_[abs(c),abs(c)]
    U=np.vstack([np.diag(c.real),np.diag(c.imag)])
    P=lam*p*(np.diag(R**(p-2))+(p-2)*(U*abs(c)**(p-4))@U.T)
    K=(B.conj().T@B).real+P
    b=D.conj().T@r
    L=(B.conj().T@J).real+np.vstack([np.diag(b.real),np.diag(b.imag)])
    da=np.linalg.solve(K,-L)
    grad[actif]+=da.T@((B.conj().T@r).real+lam*p*R**(p-2)*v)
    return grad

def ajuster(t,a,y,nom,p,iterations):
    lam={0:0,1:1,.5:.2}[p]
    for _ in range(iterations):
        if nom=='VarPro':
            F=matrice(t)
            a=interieur(F,y,a,p,lam)
            t=(t-.04*derivee(F,y,a,p,lam))%65
        else:
            pas=.001 if nom=='none' else 1.
            t,a=pgd_step(modele,y,t,a,preconditioner=nom,step_size=pas,solver='pinv')
            t%=65
            a=prox(a,p,lam*(pas if nom=='none' else 1/(65*modele.Eg)))
    if nom=='VarPro':
        a=interieur(matrice(t),y,a,p,lam)
    return t,a

def evaluer(t,a,vrai):
    err=distance(t[np.argsort(abs(a))[-3:]],vrai)/np.sqrt(3)
    trois=(abs(a)>.2).sum()==3
    return err,trois,trois and err<.25

def comparaison():
    rng=np.random.default_rng(20261230)
    res=np.empty((30,3,5,3))
    for j in range(30):
        while True:
            vrai=rng.uniform(0,65,3)
            if np.diff(np.r_[np.sort(vrai),min(vrai)+65]).min()>=8:
                break
        y=mesure(rng,vrai,rng.permutation([1,2,3])*np.exp(2j*np.pi*rng.random(3)),30)
        t=(np.arange(16)+rng.random())*65/16
        a=np.linalg.lstsq(matrice(t),y,rcond=None)[0]
        for u,p in enumerate([0,1,.5]):
            for k,nom in enumerate(['none','diag','block','full','VarPro']):
                res[j,u,k]=evaluer(*ajuster(t.copy(),a.copy(),y,nom,p,80),vrai)
        print(j+1,res[:j+1,:,:,2].sum(0).tolist(),flush=True)
    np.save('comparaison.npy',res)
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    for i,nom in enumerate(['Sans pénalisation',r'$\ell_1$',r'$\ell_{1/2}$']):
        ax.bar(np.arange(5)+.25*(i-1),100*res[:,i,:,2].mean(0),.25,label=nom)
    ax.set_xticks(range(5),['Sans préc.','Diagonale','Par blocs','Complète','VarPro'])
    ax.set_ylabel('Succès (%)')
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1))
    fig.savefig('varpro_sparse_overparam.pdf')

def cent():
    rng=np.random.default_rng(20261231)
    boot=np.random.default_rng(20261232)
    res=np.empty((5,10,4))
    for i,d in enumerate([1,1.3,1.5,1.7,2]):
        for j in range(10):
            vrai,y=scene(rng,d,30,3)
            h=time.perf_counter()
            t,a=ajuster(np.arange(100)*.65,np.ones(100,complex),y,'VarPro',1,160)
            res[i,j]=[*evaluer(t,a,vrai),time.perf_counter()-h]
        x=res[i]
        e=np.median(x[boot.integers(10,size=(10000,10))],axis=1).std(0)
        print(d,np.median(x[:,0]),e[0],x[:,0].max(),*x[:,1:3].mean(0),np.median(x[:,3]),e[3],flush=True)
    np.save('cent.npy',res)

if __name__=='__main__':
    comparaison()
    cent()
