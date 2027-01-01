"""Reproduction des deux expériences de suivi du chapitre II.7.
Exécuter dans un répertoire vide avec Python, NumPy 2.3.5 et Matplotlib 3.10.8.
Les deux variantes à 40 pas partagent les mêmes données et initialisations.
Les 100 premiers tirages servent à la figure à 200 pas.
Le taux de décrochage est mesuré sur une observation indépendante après 40 pas.


MIT License

Copyright (c) 2025 Gabet Joseph

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""
import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations

def unpack_params(params, shapes, dtypes):
    """Unpack params back into matrices with given shapes and dtypes."""
    idx = 0
    matrices = []
    for shape, dtype in zip(shapes, dtypes):
        size = np.prod(shape)
        values = params[idx:idx + size]
        matrix = values.reshape(shape).astype(dtype)
        matrices.append(matrix)
        idx += size
    return matrices

def TFD1D(freqs1, freqs2): # vectorized
    # Convertir les listes en tableaux numpy
    f1 = np.array(freqs1)
    f2 = np.array(freqs2)
    # Créer une grille de valeurs pour f1 et f2
    F1, F2 = np.meshgrid(f1, f2, indexing='ij')
    # Calculer la matrice TFD directement
    TFD = np.exp(2j * np.pi * F1 * F2)
    return TFD

def sample_uniform_frequencies_1d(n, bound=0.5):
    # Calculer le nombre de points dans chaque dimension
    N = 2 * n + 1
    # Générer une grille uniforme de points entre -0.5 et 0.5
    grid_1d = np.linspace(-bound, bound, N)
    return grid_1d

class Gauss1D():

  def __init__(self, n=0, sigma=1):
    self.n = n
    self.sigma = sigma

    self.g_ = np.array([])
    self.g()

  def fourier(self, w):
    return np.exp(-2 * (w * self.sigma * np.pi)**2)

  def g(self):
    if len(self.g_) == 0:
      freqs = sample_uniform_frequencies_1d(self.n)
      self.g_ = np.array([self.fourier(f) for f in freqs])
    return self.g_

  def compute(self, t):
    t_array = np.array(t)
    return (1/(self.sigma*np.sqrt(2*np.pi))) * np.exp(-t_array**2/(2* self.sigma**2))

  def computeK(self, t):
    t = np.array(t)
    freqs = sample_uniform_frequencies_1d(self.n)
    if len(t.shape) == 0:
        return np.sum(np.abs(self.g())**2 * np.exp(2j * np.pi * freqs * t))
    V = np.exp(2j * np.pi * np.outer(freqs, t))
    return np.sum(np.abs(self.g())**2 * V.T, axis=1).reshape(t.shape)

  def computeK_p(self, t):
      t = np.array(t)
      freqs = sample_uniform_frequencies_1d(self.n)
      if len(t.shape) == 0:
          return np.sum(2j * np.pi * freqs * np.abs(self.g())**2 * np.exp(2j * np.pi * freqs * t))
      V = np.exp(2j * np.pi * np.outer(freqs, t))
      return np.sum(np.abs(self.g())**2 * (2j * np.pi * freqs) * V.T, axis=1).reshape(t.shape)

  def computeK_pp(self, t):
      t = np.array(t)
      freqs = sample_uniform_frequencies_1d(self.n)
      if len(t.shape) == 0:
          return np.sum((2j * np.pi * freqs)**2 * np.abs(self.g())**2 * np.exp(2j * np.pi * freqs * t))
      V = np.exp(2j * np.pi * np.outer(freqs, t))
      return np.sum(np.abs(self.g())**2 * (2j * np.pi * freqs)**2 * V.T, axis=1).reshape(t.shape)

  def computeK_pp0(self):
      return self.computeK_pp(0)

import numpy as np

def compute_z(a, tau, g, freqs):
    # Calcule la matrice d'exponentielles avec np.outer
    exp_matrix = np.exp(2j * np.pi * np.outer(freqs, tau))  # forme : (len(freqs), len(tau))
    # Effectue le produit matriciel sur la seconde dimension, puis multiplie par g élément par élément
    return g * exp_matrix.dot(a)

def grad_approx_perso(kernel, theta_pred, data_observed, freqs):
    r = len(theta_pred) // 2
    a = theta_pred[:r]
    tau = theta_pred[r:]

    # Construction de la matrice des différences de tau de taille (r, r)
    tau_diff_matrix = tau[:, None] - tau[None, :]

    # Calcul vectorisé des matrices de kernel
    k_matrix = kernel.computeK(tau_diff_matrix)
    kp_matrix = kernel.computeK_p(tau_diff_matrix)

    # Préparation de kernel_g et des données observées
    kernel_g = np.conj(kernel.g()).flatten()
    data_observed = data_observed.flatten()
    freqs = freqs.flatten()

    # Calcul de la matrice d'exponentielles pour le terme en tau
    exp_term = np.exp(-2j * np.pi * np.outer(tau, freqs))

    # Première partie du gradient (associée à a)
    # Pour chaque j : somme_i(a[i]*k_matrix[j,i]) - somme_k(kernel_g[k]*data_observed[k]*exp_term[j,k])
    grad_a = k_matrix.dot(a) - exp_term.dot(kernel_g * data_observed)

    # Seconde partie du gradient (associée à tau)
    # Terme 1 : np.conj(a[j]) * somme_i(a[i]*kp_matrix[j,i]) pour chaque j
    term1 = np.conj(a) * (kp_matrix.dot(a))
    # Terme 2 : np.conj(a[j]) * somme_k(kernel_g[k]*data_observed[k]*(-2j*np.pi*freqs[k])*exp_term[j,k])
    Y = -2j * np.pi * freqs * (kernel_g * data_observed)
    term2 = np.conj(a) * (exp_term.dot(Y))

    # On conserve la partie réelle pour le gradient sur tau
    grad_tau = np.real(term1) - np.real(term2)

    # Concatène les deux parties pour former le gradient complet
    return np.concatenate([grad_a, grad_tau])

def min_norm_permuted_theta(theta_est, theta_star):
    """
    Calcule la norme minimale ||theta_est - theta_star_perm|| sur toutes les permutations
    de la partie position de theta_star, en appliquant la même permutation aux amplitudes.

    On suppose que theta est structuré comme suit:
    theta = [a1, a2, ..., a_N, tau1, tau2, ..., tau_N]

    Paramètres:
    - theta_est (numpy array): Estimation du vecteur theta
    - theta_star (numpy array): Vecteur theta "vrai"

    Retourne:
    - float: La norme minimale calculée sur toutes les permutations possibles
    """
    # Nombre d'éléments par bloc (amplitudes et positions)
    r = len(theta_est) // 2

    # Séparation en amplitudes et positions pour theta_est et theta_star
    a_est, tau_est = theta_est[:r], theta_est[r:]
    a_star, tau_star = theta_star[:r], theta_star[r:]

    min_error = float('inf')

    # Considérer toutes les permutations d'indices pour la partie positions
    for perm in permutations(range(r)):
        # Appliquer la permutation sur les positions et les amplitudes associées
        a_star_perm = a_star[list(perm)]
        tau_star_perm = tau_star[list(perm)]
        # Reconstruire le vecteur theta après permutation
        theta_star_perm = np.concatenate([a_star_perm, tau_star_perm])
        error = np.linalg.norm(theta_est - theta_star_perm)
        min_error = min(min_error, error)

    return min_error


def min_norm_permuted_tau(theta_est, theta_star):
    """
    Calcule la norme minimale ||tau_est - tau_star_perm|| sur toutes les permutations
    de la partie position de theta_star, en ignorant les amplitudes.

    On suppose que theta est structuré comme suit:
    theta = [a1, a2, ..., a_N, tau1, tau2, ..., tau_N]

    Paramètres:
    - theta_est (numpy array): Estimation du vecteur theta
    - theta_star (numpy array): Vecteur theta "vrai"

    Retourne:
    - float: La norme minimale calculée sur toutes les permutations possibles des positions
    """
    # Nombre d'éléments de positions (tau)
    r = len(theta_est) // 2

    # Extraire les positions (tau) pour theta_est et theta_star
    tau_est = theta_est[r:]
    tau_star = theta_star[r:]

    min_error = float('inf')

    # Considérer toutes les permutations des indices pour la partie positions
    for perm in permutations(range(r)):
        tau_star_perm = tau_star[list(perm)]
        error = np.linalg.norm(tau_est - tau_star_perm)
        min_error = min(min_error, error)

    return min_error

def add_noise(y_current, snr_db):
    # Calcul de la puissance du signal
    signal_power = np.mean(np.abs(y_current)**2)

    # Conversion du SNR de dB à linéaire
    snr_linear = 10**(snr_db/10)

    # Calcul de la puissance du bruit
    noise_power = signal_power / snr_linear

    # Génération du bruit (pour un signal complexe)
    noise = np.sqrt(noise_power/2) * (np.random.randn(*y_current.shape) + 1j*np.random.randn(*y_current.shape))

    # Signal bruité
    y_noisy = y_current + noise
    return y_noisy

# Define the Gaussian kernel in spatial domain
def gauss1d(x, sigma, tau):
    return (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(- (x - tau) ** 2 / (2 * sigma ** 2))

def compute_theta_star_sequence(time_steps, min_distance=5.0, threshold_ratio=1.5):
    theta_star_sequence = []
    for t in range(time_steps):
        # Time variable (no scaling factor)
        time_var = t

        # Define deterministic functions for a_star and tau_star
        # Amplitudes vary sinusoidally and positions move linearly
        a_star = np.array([
            0.3 + 0.2 * np.sin(0.2 * time_var),
            0.3 + 0.2 * np.sin(0.2 * time_var + 2 * np.pi / 3),
            0.3 + 0.2 * np.sin(0.2 * time_var + 4 * np.pi / 3)
        ])
        # Ensure amplitudes are non-negative
        a_star = np.clip(a_star, 0, None)
        # Normalize amplitudes to sum to 1
        a_star /= np.sum(a_star)

        # Enforce threshold on a_max / a_min ratio
        a_max = np.max(a_star)
        a_min = np.min(a_star)

        if a_max / a_min < threshold_ratio:
            # Adjust the minimum value to ensure ratio meets the threshold
            target_min = a_max / threshold_ratio
            scale_factor = (1 - target_min) / (np.sum(a_star) - a_min)
            a_star = np.clip(a_star * scale_factor, target_min, None)
            # Normalize again to sum to 1
            a_star /= np.sum(a_star)


        # Initial tau_star with linear movement
        tau_star = np.array([
            -6 + 0.1 * time_var,
            -3 + 0.05 * time_var,
             5 - 0.08 * time_var
        ])


        for i in range(len(tau_star) - 1):
            for j in range(i + 1, len(tau_star)):
                # Calculate the distance between two points
                distance = abs(tau_star[i] - tau_star[j])
                if distance < min_distance:
                    # Adjust positions
                    adjustment = (min_distance - distance) / 2
                    tau_star[i] -= adjustment
                    tau_star[j] += adjustment



        # Concatenate to form theta_star
        theta_star = np.concatenate((a_star, tau_star))
        theta_star_sequence.append(theta_star)
    return theta_star_sequence

# Compute the sequence of theta_star
# Spatial grid for plotting densities
x = np.linspace(-10, 10, 500)
time_steps = 150  # Total number of time steps

n=16
N=2*n+1
freqs = sample_uniform_frequencies_1d(n)
sigma = 1
kernel = Gauss1D(n, sigma)
g_star = kernel.fourier(freqs) + 0j

theta_star_sequence = compute_theta_star_sequence(time_steps)
r = len(theta_star_sequence[0]) // 2


S_err = lambda theta : np.max([np.abs(theta[:r] - theta_star[:r])/np.abs(theta_star[:r]), np.sqrt(np.abs(kernel.computeK_pp0()))*np.abs(theta[r:] - theta_star[r:])])

F_second = np.abs(kernel.computeK_pp0())
def P_k(a):
  return np.diag(np.concatenate( [np.ones(len(a)), 1/F_second * (np.abs(a)**-2)] ))

def compute_crb_tau(theta_star, snr_db):
    """
    Calcule la borne de Cramér-Rao pour la partie position (tau) du vecteur de paramètres theta_star
    avec le SNR en dB donné, en ignorant les amplitudes.

    Modèle :
      z[k] = sum_{j=0}^{r-1} a_star[j] * g_star[k] * exp(2πi * tau_star[j] * freqs[k])

    On suppose que les paramètres theta_star = [a_0,...,a_{r-1}, tau_0,...,tau_{r-1}]
    sont réels, et que les fonctions/variables g_star, freqs et compute_z sont définies ailleurs.

    Paramètres :
      theta_star : np.array
          Vecteur de paramètres vrai de longueur 2*r (les amplitudes puis les positions).
      snr_db : float
          Rapport signal sur bruit en dB.

    Renvoie :
      crb_tau_norm : float
          Borne inférieure sur la norme de l'erreur d'estimation pour les positions
          (sqrt(trace(CRB_tau_matrix))).
      CRB_tau_matrix : np.array
          Matrice CRB pour les positions (inverse de la FIM partielle).
    """
    # Nombre d'éléments par bloc
    r = len(theta_star) // 2
    a_star = theta_star[:r]
    tau_star = theta_star[r:]

    # Calcul du signal sans bruit pour obtenir la puissance du signal
    # compute_z doit être défini dans votre environnement et dépend de g_star et freqs.
    f = compute_z(a_star, tau_star, g_star, freqs)
    N = len(freqs)

    # Puissance moyenne du signal et calcul de sigma^2 à partir du SNR
    signal_power = np.mean(np.abs(f)**2)
    snr_linear = 10**(snr_db / 10)
    sigma2 = signal_power / snr_linear

    # Construction de la matrice Jacobienne pour les paramètres tau seulement.
    J_tau = np.zeros((N, r), dtype=complex)
    for k in range(N):
        for j in range(r):
            J_tau[k, j] = a_star[j] * g_star[k] * (2 * 1j * np.pi * freqs[k]) * \
                          np.exp(2 * 1j * np.pi * tau_star[j] * freqs[k])

    # Calcul de la FIM pour tau uniquement.
    FIM_tau = (2 / sigma2) * np.real(np.conjugate(J_tau).T @ J_tau)

    if np.linalg.matrix_rank(FIM_tau) < r:
        return np.nan, np.full_like(FIM_tau, np.nan)
    try:
        CRB_tau_matrix = np.linalg.inv(FIM_tau)
        crb_tau_norm = np.sqrt(np.trace(CRB_tau_matrix))
    except np.linalg.LinAlgError:
        CRB_tau_matrix = np.full_like(FIM_tau, np.nan)
        crb_tau_norm = np.nan

    return crb_tau_norm, CRB_tau_matrix


def compute_crb_tau_values(theta_star_sequence, snr_db):
    """
    Calcule la borne de Cramér-Rao pour la partie position (tau) pour chaque
    vecteur de paramètres d'une séquence.

    Paramètres :
      theta_star_sequence : list ou np.array
          Séquence (de longueur T) des vecteurs de paramètres vrais (chacun de longueur 2*r).
      snr_db : float
          Rapport signal sur bruit en dB.

    Renvoie :
      crb_tau_vals : np.array
          Tableau des valeurs CRB pour les positions (borne sur l'erreur en norme)
          pour chaque pas de temps.
    """
    time_steps = len(theta_star_sequence)
    crb_tau_vals = np.zeros(time_steps)
    for t in range(time_steps):
        crb_tau_norm, _ = compute_crb_tau(theta_star_sequence[t], snr_db)
        crb_tau_vals[t] = crb_tau_norm
    return crb_tau_vals

# Loss function
def MSE_loss(params, y_current):
    shapes = [(r), (r)]  # Add dtype if needed
    dtypes = [complex, complex]
    a, tau = unpack_params(params, shapes, dtypes)
    z = compute_z(a, tau, g_star, freqs).reshape(-1,1)
    return 0.5 * np.linalg.norm(y_current - z) ** 2

# Preconditioned gradient descent function
def preconditioned_gradient_descent(loss_func, initial_point, y_current, learning_rate=0.01, momentum=0.9, max_iters=200):
    point = np.array(initial_point, dtype=float)
    velocity = np.zeros_like(point)
    loss_values = []
    for i in range(max_iters):
        gradient = grad_approx_perso(kernel, point, y_current, freqs).real
        a = point[:r]
        velocity = momentum * velocity - learning_rate * P_k(a) @ gradient
        point = point + velocity
        point[:r] = np.abs(point[:r])
        loss = loss_func(point, y_current)
        loss_values.append(loss)
    return point, loss_values

truth=np.array(theta_star_sequence)
w=2*np.pi*freqs
g=g_star.real
def solve(b,y,k,m):
 x=b.copy()
 v=np.zeros_like(x)
 for _ in range(k):
  a=x[:,:3]
  ph=x[:,3:,None]*w
  c=np.cos(ph)*g
  s=np.sin(ph)*g
  u=np.einsum('ij,ijk->ik',a,c)-y.real
  h=np.einsum('ij,ijk->ik',a,s)-y.imag
  dot=lambda f,b:np.einsum('ijk,ik->ij',f,b)
  v[:,:3]=m*v[:,:3]-.1*(dot(c,u)+dot(s,h))
  v[:,3:]=m*v[:,3:]-.1*(dot(c,w*h)-dot(s,w*u))/(F_second*a)
  x+=v
  x[:,:3]=np.abs(a)
 return x
rng=np.random.default_rng(2025)
Y=np.array([compute_z(z[:3],z[3:],g_star,freqs) for z in truth])
def noisy(y,n):
 return y+np.sqrt(np.mean(abs(y)**2)/2e4)*(rng.normal(size=(n,N))+1j*rng.normal(size=(n,N)))
print('range',truth[:,3:].min(),truth[:,3:].max(),'min distance',np.diff(np.sort(truth[:,3:]),axis=1).min(),'amplitude ratio',np.min(truth[:,:3].max(1)/truth[:,:3].min(1)))
for i in [0,45,75,90,120,149]:
 y=noisy(Y[i],1);x=truth[i]+rng.normal(size=6)*.01
 for k,m in [(40,0),(40,.2),(200,.2)]:
  ref=preconditioned_gradient_descent(MSE_loss,x,y.reshape(-1,1),.1,m,k)[0]
  np.testing.assert_allclose(solve(x[None],y,k,m)[0],ref,rtol=1e-9,atol=1e-10)
print('18 vérifications réussies')
rng=np.random.default_rng(2025)
x=truth[0]+rng.normal(size=(200,6))*.01
data=np.array([noisy(y,200) for y in Y])
last=noisy(Y[-1],200)
crb=compute_crb_tau_values(theta_star_sequence,40)
np.save('crb',crb)
decrochages=[]
for k,m,n,name in [(40,0,200,'plain'),(40,.2,200,'moment'),(200,.2,100,'full')]:
 b=x[:n].copy();errs=[]
 for i in range(150):
  b=solve(b,data[i,:n],k,m)
  errs.append(np.linalg.norm(np.sort(b[:,3:])-np.sort(truth[i,3:]),axis=1))
 e=np.array(errs)
 assert np.isfinite(e).all()
 np.save(name,e)
 print(name,np.max(np.median(e,axis=1)),np.mean(e[-1]))
 if k == 40:
  final=solve(b,last[:n],40,m)
  err=np.array([min_norm_permuted_theta(z,truth[-1]) for z in final])
  nombre=int((err>.1).sum())
  methode='Avec momentum' if m else 'Sans momentum'
  decrochages.append([methode,n,nombre,100*nombre/n])
  print(methode, nombre, 'décrochages sur', n)

import csv
with open('decrochages.csv','w',encoding='utf-8',newline='') as fichier:
 tableau=csv.writer(fichier)
 tableau.writerow(['Méthode','Réalisations','Décrochages','Taux (%)'])
 tableau.writerows(decrochages)

import numpy as np, matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':11,'mathtext.fontset':'dejavuserif','pdf.fonttype':42})
crb=np.load('crb.npy')
for j in range(2):
 fig,ax=plt.subplots(figsize=(6.3,3.55))
 fig.subplots_adjust(left=.128,bottom=.168,right=.974,top=.81)
 ax.set_yscale('log')
 ax.grid(True,which='major',lw=.55,color='#cad1d7')
 ax.grid(True,which='minor',axis='y',lw=.3,color='#e1e6e9')
 ax.set_axisbelow(True)
 t=np.arange(150)
 ax.set(xlim=(0,149),xlabel='Pas de temps',ylabel=r'Erreur de localisation $\mathrm{md}_2$')
 if j==0:
  x=np.load('full.npy');v=x.mean(1);sd=x.std(1)
  ax.plot(t,v,color='#af3d2c',lw=1.35,label='Erreur moyenne')
  ax.fill_between(t,v-sd,v+sd,color='#cc4e38',alpha=.21,label='± un écart-type',lw=0)
  ax.set_ylim(.003,1)
  title='suivi_200'
 else:
  for name,color,style,lab in [('plain','#14568e','-','Sans momentum'),('moment','#bc441a','--','Avec momentum')]:
   a,b,c=np.percentile(np.load(name+'.npy'),[25,50,75],axis=1)
   ax.fill_between(t,a,c,color=color,alpha=.21,lw=0)
   ax.plot(t,b,style,color=color,lw=1.35,label=lab)
  ax.set_ylim(.003,5);title='suivi_40'
 ax.plot(t,crb,':',lw=1.6,color='black',label='Cramér–Rao')
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False,ncol=3,fontsize=10,columnspacing=1.1,handlelength=2,handletextpad=.45)
 fig.savefig(title+'.pdf')
 fig.savefig(title+'.png',dpi=92)
