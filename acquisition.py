"""Densités optimisées et conditionnement du chapitre III.2."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

from scipy.stats import gaussian_kde

n=1
plt.rcParams.update({
    'font.size': 16 + n,
    'axes.titlesize': 18 + n,
    'axes.labelsize': 16 + n,
    'xtick.labelsize': 14 + n,
    'ytick.labelsize': 14 + n,
    'legend.fontsize': 14 + n,
})


@dataclass
class Config:
    B: float = 10.0  # Demi-largeur de la bande fréquentielle
    Kfreq: int = 10001
    Delta: float = 0.3

    b_laplace: float = 0.08
    gamma_cauchy: float = 0.08
    sigma_log: float = 0.08


    Ntau: int = 3
    m_atoms_list: tuple[int, int] = (100, 500)
    n_trials: int = 2000
    rng_seed: int = 0

    Kfreq_discrete: int = 1001
    deterministic_uses_same_grid: bool = False

    use_log_x: bool = False

CFG = Config()


def w_laplace(f: np.ndarray, b: float) -> np.ndarray:
    K = 1.0 / (1.0 + (2.0 * np.pi * b * f)**2)
    return K*K

def w_cauchy_time(f: np.ndarray, gamma: float) -> np.ndarray:
    K = np.exp(-2.0 * np.pi * gamma * np.abs(f))
    return K*K  # exp(-4πγ|f|)

def w_log_mexican_hat(f: np.ndarray, sigma: float) -> np.ndarray:
    K = (2.0 * np.pi * f)**2 * np.exp(-2.0 * (np.pi**2) * (sigma**2) * (f**2))
    return K*K


def build_tau_from_delta(Ntau_desired: int, Delta: float):
    if not (0.0 < Delta <= 1.0):
        raise ValueError("Delta must be in (0,1].")
    ntau_max = int(np.floor(1.0/Delta + 1e-12))
    Ntau_eff = min(Ntau_desired, ntau_max)
    tau = np.arange(Ntau_eff, dtype=float)/Ntau_eff
    return tau, Ntau_eff


def solve_opt_density(xi, w, Delta):
    """Programme linéaire de variation totale avec prolongement nul."""
    from scipy.optimize import linprog
    from scipy.sparse import diags, eye, hstack, vstack
    n = len(xi)
    dx = xi[1]-xi[0]
    c = -dx*w.copy()
    c[[0,-1]] += w[[0,-1]]/(2*Delta)
    D = diags([-w[:-1],w[1:]],[0,1],shape=(n-1,n))
    A = vstack([hstack([s*D,-eye(n-1)]) for s in (1,-1)])
    lp = linprog(np.r_[c,np.full(n-1,1/(2*Delta))], A, np.zeros(2*n-2),
                 np.r_[np.full(n,dx),np.zeros(n-1)][None,:], [1], method="highs")
    if not lp.success:
        raise RuntimeError(lp.message)
    rho = np.maximum(0,lp.x[:n])
    # Pour un spectre pair, la réflexion conserve le critère et la masse.
    # La moyenne des deux densités est optimale par convexité de la variation totale.
    np.testing.assert_allclose(xi, -xi[::-1], atol=1e-12)
    np.testing.assert_allclose(w, w[::-1], atol=1e-12)
    rho = (rho + rho[::-1])/2
    np.testing.assert_allclose(dx*rho.sum(),1,atol=1e-8)
    np.testing.assert_allclose(np.abs(np.diff(np.r_[0,w*rho,0])).sum()/(2*Delta)-dx*w@rho,lp.fun,atol=1e-7)
    return rho, lp.fun

def sample_continuous_uniform(rng, B: float, m: int):
    return rng.uniform(-B, B, size=m)

def make_inverse_cdf_sampler_from_grid(xi: np.ndarray, rho: np.ndarray):
    dx = float(xi[1]-xi[0])
    pdf = np.clip(rho, 0.0, None)
    total = float(np.sum(pdf)*dx)
    if total <= 0:
        cdf = np.linspace(0.0,1.0,len(xi))
    else:
        cdf = np.cumsum(pdf)*dx/total
        cdf = np.clip(cdf, 0.0, 1.0); cdf[0]=0.0; cdf[-1]=1.0
    def sampler(rng, m: int):
        u = rng.uniform(0.0,1.0,size=m)
        return np.interp(u, cdf, xi)
    return sampler

def condition_number_of(GV: np.ndarray) -> float:
    return np.linalg.cond(GV)


def main(cfg: Config = CFG):
    xi = np.linspace(-cfg.B, cfg.B, cfg.Kfreq)

    kernels = [
    ("Exponentielle",
     f"b={cfg.b_laplace}",
     lambda f: w_laplace(f, cfg.b_laplace),
     r"$|\hat g(f)|^2 = (1+(2\pi b f)^2)^{-2}$"),

    ("Cauchy",
     f"γ={cfg.gamma_cauchy}",
     lambda f: w_cauchy_time(f, cfg.gamma_cauchy),
     r"$|\hat g(f)|^2 = e^{-4\pi \gamma |f|}$"),

    ("Laplacien de gaussienne",
     f"σ={cfg.sigma_log}",
     lambda f: w_log_mexican_hat(f, cfg.sigma_log),
     r"$|\hat g(f)|^2 = (2\pi f)^4 e^{-4\pi^2\sigma^2 f^2}$"),
    ]


    fig1, axes1 = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True)
    axes1 = np.atleast_1d(axes1).ravel()

    w_list, rho_list, titles = [], [], []
    for ax, (name, param, wfun, subtitle) in zip(axes1, kernels):
        w_raw = wfun(xi)
        w = w_raw / (np.max(w_raw) + 1e-16)
        rho, _ = solve_opt_density(xi, w, cfg.Delta)
        np.savez(f"profil_{len(w_list)}.npz",frequence=xi,puissance=w,densite=rho)
        w_list.append(w); rho_list.append(rho); titles.append(f"\n{name}, {param}\n{subtitle}")

        ax.plot(xi, w, label=r"$|\hat{g}(f)|^2$", linewidth=1.6)
        ax.plot(xi, rho, label=r"$\varpi(f)$", linewidth=1.6)
        ax.plot(xi, w*rho, color="green", label=r"$|\hat{g}(f)|^2\,\varpi(f)$", linewidth=1.6)
        ax.set_title(titles[-1]); ax.grid(True, alpha=0.15)

    for ax in axes1: ax.set_xlabel("Fréquence")
    axes1[0].set_ylabel("amplitude")
    handles1, labels1 = axes1[0].get_legend_handles_labels()
    fig1.legend(handles1, labels1, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.10))
    plt.tight_layout()
    plt.savefig("sampling_optimal_densities_3kernels_exp_cauchy_log.pdf", dpi=150, bbox_inches="tight")
    plt.close()

    rng = np.random.default_rng(cfg.rng_seed)
    tau, _ = build_tau_from_delta(cfg.Ntau, cfg.Delta)

    xi_disc = np.linspace(-cfg.B, cfg.B, cfg.Kfreq_discrete)
    m_list = list(cfg.m_atoms_list)
    for m in m_list:
        if m > len(xi_disc): raise ValueError(f"m_atoms ({m}) > Kfreq_discrete ({len(xi_disc)})")

    fig2, axes2 = plt.subplots(2, 3, figsize=(13, 7.4), sharex=False)
    axes2 = np.array(axes2)

    samplers = [make_inverse_cdf_sampler_from_grid(xi, rho) for rho in rho_list]

    for row_i, m in enumerate(m_list):
        for col_j, ((name, param, wfun, subtitle), w_arr, rho_arr, sampler_rho) in enumerate(zip(kernels, w_list, rho_list, samplers)):
            ax = axes2[row_i, col_j]

            if cfg.deterministic_uses_same_grid:
                idx_det = np.linspace(0, len(xi_disc)-1, m, dtype=int)
                f_det = xi_disc[idx_det]
            else:
                f_det = np.linspace(-cfg.B, cfg.B, m)

            # Les spectres de puissance pondèrent les lignes de la matrice.
            kappa_cont_u, kappa_cont_rho, kappa_disc_u = [], [], []

            for _ in range(cfg.n_trials):
                f_u_cont = sample_continuous_uniform(rng, cfg.B, m)
                f_r_cont = sampler_rho(rng, m)
                idx_disc = rng.choice(len(xi_disc), size=m, replace=False)
                f_u_disc = xi_disc[idx_disc]

                w_interp = lambda fvals: np.interp(fvals, xi, w_arr)
                g_u_cont = w_interp(f_u_cont)
                g_r_cont = w_interp(f_r_cont)
                g_u_disc = w_interp(f_u_disc)

                V_u_cont = np.exp(-2j*np.pi*np.outer(f_u_cont, tau))
                V_r_cont = np.exp(-2j*np.pi*np.outer(f_r_cont, tau))
                V_u_disc = np.exp(-2j*np.pi*np.outer(f_u_disc, tau))

                GV_u_cont = (g_u_cont[:,None]) * V_u_cont
                GV_r_cont = (g_r_cont[:,None]) * V_r_cont
                GV_u_disc = (g_u_disc[:,None]) * V_u_disc

                kappa_cont_u.append(condition_number_of(GV_u_cont))
                kappa_cont_rho.append(condition_number_of(GV_r_cont))
                kappa_disc_u.append(condition_number_of(GV_u_disc))

            kappa_cont_u   = np.asarray(kappa_cont_u)
            kappa_cont_rho = np.asarray(kappa_cont_rho)
            kappa_disc_u   = np.asarray(kappa_disc_u)

            g_det = np.interp(f_det, xi, w_arr)
            V_det = np.exp(-2j*np.pi*np.outer(f_det, tau))
            GV_det = (g_det[:,None]) * V_det
            kappa_det = condition_number_of(GV_det)

            np.savez(f"condition_{m}_{col_j}.npz", uniforme=kappa_cont_u,
                     optimise=kappa_cont_rho, discret=kappa_disc_u, fixe=kappa_det)
            print(m, name, np.median(kappa_cont_u),np.median(kappa_cont_rho),kappa_det,flush=True)
            c1, b1, p1 = ax.hist(kappa_cont_u,   bins=50, alpha=0.20, density=True, label="Continu uniforme")
            c2, b2, p2 = ax.hist(kappa_cont_rho, bins=50, alpha=0.20, density=True, label=r"Continu optimisé ($\varpi$)")
            c3, b3, p3 = ax.hist(kappa_disc_u,   bins=50, alpha=0.20, density=True, label="Discret uniforme")

            def add_kde(data, patches, ax_):
                kde = gaussian_kde(data)
                x = np.linspace(float(np.min(data)), float(np.max(data)), 500)
                y = kde(x)
                color = patches[0].get_facecolor()
                ax_.plot(x, y, linestyle="--", color=color, linewidth=2, alpha=0.9)

            add_kde(kappa_cont_u,   p1, ax)
            add_kde(kappa_cont_rho, p2, ax)
            add_kde(kappa_disc_u,   p3, ax)

            ax.axvline(kappa_det, linestyle="--", color="red", linewidth=2.0,
                       label="Discret déterministe", alpha=0.9)

            if cfg.use_log_x: ax.set_xscale("log")


            if row_i == 0:
                ax.set_title(f"\n{name}\n{param}")
            else:
                ax.set_title("")

            ax.grid(True, alpha=0.15)

            if col_j == 0:
                ax.set_ylabel(f"m = {m}")
            fig2.supylabel("Densité")


            fig2.supxlabel(r"Conditionnement de la matrice pondérée par $|\hat g|^2$")


    handles2, labels2 = axes2[0,0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))

    plt.tight_layout()
    plt.savefig("sampling_condnum_hist_3kernels_2m_exp_cauchy_log.pdf", dpi=150, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()

