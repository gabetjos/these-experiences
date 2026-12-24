"""Contrôles numériques indépendants des illustrations et des chronométrages."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from projection import interieur, derivee, matrice
from acquisition import build_tau_from_delta, w_laplace, condition_number_of
from multi import erreur
from rapprochement import distance

def verifier():
    t=np.array([1.,8.,18.])
    y=matrice(t+.05)@np.array([2+1j,3j,2-2j])
    for p,lam in [(0,0),(1,1),(.5,.2)]:
        def valeur(x):
            F=matrice(x)
            a=interieur(F,y,np.ones(3,complex),p,lam)
            return .5*np.linalg.norm(F@a-y)**2+lam*np.sum(abs(a)**p)
        F=matrice(t)
        a=interieur(F,y,np.ones(3,complex),p,lam)
        h=1e-5
        num=np.array([(valeur(t+e*h)-valeur(t-e*h))/(2*h) for e in np.eye(3)])
        np.testing.assert_allclose(num,derivee(F,y,a,p,lam),rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(distance(t[[1,2,0]]+65,t),0,atol=1e-12)
    np.testing.assert_allclose(erreur(np.array([[.9,.05]]),np.array([.05,-.1])),0,atol=1e-12)
    tau,_=build_tau_from_delta(3,.3)
    f=np.linspace(-10,10,100)
    V=np.exp(-2j*np.pi*np.outer(f,tau))
    w=w_laplace(f,.08)
    valeurs=np.linalg.eigvalsh(V.conj().T@(w[:,None]*V))
    np.testing.assert_allclose(condition_number_of(np.sqrt(w)[:,None]*V),np.sqrt(valeurs[-1]/valeurs[0]))
    print('Gradients, appariements et pondération spectrale vérifiés.')

if __name__=='__main__':
    verifier()
