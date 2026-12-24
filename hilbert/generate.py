from pathlib import Path
import numpy as np
from scipy.optimize import brentq

OUT = Path("figures")
PI = np.pi


def save(name, header, *columns):
    np.savetxt(OUT / (name + ".dat"), np.column_stack(columns),
               fmt="%.16g", header=header, comments="")


def profiles():
    u = np.linspace(-9, 9, 361)
    functions = [lambda s: abs(u) <= s, lambda s: np.exp(-.5*(u/s)**2),
                 lambda s: 1/(1+(u/s)**4),
                 lambda s: np.where(abs(u)<=s, np.cos(PI*u/(2*s))**2, 0)]
    keys, curves = [], []
    for p, profile in enumerate(functions):
        for s in (2, 4, 6):
            keys.append(f"p{p}s{s}")
            curves.append(profile(s))
    save("weight_families", "u " + " ".join(keys), u, *curves)


def bandwidth():
    cutoffs = np.loadtxt(Path(__file__).parent / "inputs/bandwidth_cutoffs.txt", dtype=int)
    columns = {"B": cutoffs + .5}
    for family in ("rect", "gauss", "rational", "cosine"):
        for fixed in ([False] if family == "rect" else [False, True]):
            prefix = family + ("_fixed_" if fixed else "_")
            deviations, bounds = [], []
            for n in cutoffs:
                u = np.arange(-n, n + 1)
                s = 4 if fixed else (n if family == "cosine" else n / 8)
                if family == "rect":
                    a = np.ones_like(u)
                elif family == "gauss":
                    a = np.exp(-.5 * (u / s)**2)
                elif family == "rational":
                    a = 1 / (1 + (u / s)**4)
                else:
                    a = np.where(abs(u) <= s, np.cos(PI*u/(2*s))**2, 0)
                w = PI*u
                phase = np.exp(1j*np.outer(w, [0, .3]))
                matrix = np.hstack((phase*np.sqrt(a/a.sum())[:, None],
                    phase*(-1j*w*np.sqrt(a/(a*w*w).sum()))[:, None]))
                deviations.append(np.linalg.norm(matrix.conj().T@matrix - np.eye(4), 2))
                variation = max(np.abs(np.diff(t, prepend=0, append=0)).sum()/t.sum()
                                for t in (a, a*w*w))
                bounds.append(1.25*(2/.3 - 1)*variation)
            columns[prefix + "deviation"] = deviations
            columns[prefix + "bound"] = bounds
    save("bandwidth_scaling", " ".join(columns), *columns.values())


def interpolants():
    nodes = np.arange(-3,4)
    a = np.array([0,.25,.7,1,.7,.25,0])
    save("interpolant_samples", "f a", nodes,a)
    rows = []
    t = np.linspace(0,1,81)
    for i,(left,right) in enumerate(zip(a,a[1:])):
        early = left+(right-left)*np.clip(4*t,0,1)
        late = left+(right-left)*np.clip(4*t-3,0,1)
        rows.extend(zip(nodes[i]+t,np.maximum(early,late),np.minimum(early,late)))
    save("interpolants","f upper lower",*np.array(rows).T)


def directional():
    switch = np.arctan(3.)
    theta = np.r_[np.linspace(0,switch,401),np.linspace(switch,PI/2,101)[1:]]
    one = np.where(theta<=switch,np.cos(theta)+np.sin(theta)+np.sin(theta)**2/(4*np.cos(theta)),np.nan)
    save("op_var_integrand","theta one_sided polarization polarization_active",
         theta,one,np.full_like(theta,2),np.where(theta>=switch,2,np.nan))


def rational(delta):
    # Poisson summation of P(f) and its first two Fourier derivatives.
    period = 2*delta+.1
    k = 3*PI/np.sqrt(2)
    i0 = k/2
    i1 = 2*k*k*i0
    def moments(t):
        x = t+period*np.arange(-24,25)
        v = k*abs(x)
        h = i0*np.exp(-v)
        return np.array([sum(h*(np.cos(v)+np.sin(v))),
                         sum(-2*k*h*np.sin(v)*np.sign(x)),
                         sum(2*k*k*h*(np.cos(v)-np.sin(v)))])
    e0,_,e1 = moments(0)
    c0,c1,c2 = moments(delta)
    cross = [[c0/e0,c1/np.sqrt(e0*e1)],[-c1/np.sqrt(e0*e1),c2/e1]]
    radius = np.linalg.svd(cross,compute_uv=False)[0]
    # The positive-index derivative weights peak at one of these two integers.
    u = np.array([np.floor(1.5*period),np.ceil(1.5*period)])
    v1 = 4*max((2*PI*u/period)**2/(1+(u/(1.5*period))**4))
    correction = 1.25*(period/delta-1)*max(2/e0,v1/e1)/period
    common = i1+8*(PI**2+3)*i0/(9*delta**2)
    spread = 6*PI**3/delta+16/delta**3
    lower = min((i0-4/(3*delta))/e0,(common-spread)/e1)
    upper = max((i0+4/(3*delta))/e0,(common+spread)/e1)
    return 1-correction,1+correction,lower,upper,1-radius,1+radius


def comparison():
    roots = [brentq(lambda d: rational(d)[i],.33,.7,xtol=5e-15) for i in (0,2)]
    (OUT/"rational_thresholds.tex").write_text(
        "\\def\\thresholdAH{%.12f}\n\\def\\thresholdBS{%.12f}\n" % tuple(roots))
    rows = []
    for delta in np.loadtxt(Path(__file__).parent / "inputs/rational_separations.txt"):
        edges = np.sqrt(np.maximum(0,rational(delta)))
        cond = [hi/lo if lo else np.nan for lo,hi in edges.reshape(3,2)]
        rows.append([delta,*edges,*cond])
    save("rational_comparison","Delta ah_min ah_max bs_min bs_max actual_min actual_max ah_cond bs_cond actual_cond",*np.array(rows).T)


if __name__ == "__main__":
    profiles()
    bandwidth()
    interpolants()
    comparison()
    directional()
    constants = {
        "operator_variation_obstruction": .5 + np.sqrt(3)/2 + np.arcsinh(np.sqrt(2))/2,
        "quadratic_form_obstruction": 1 + 1/np.sqrt(2),
        "directional_integral": 1 + 5/(4*np.sqrt(10)) + np.arcsinh(3)/4 + 2*np.arctan(1/3),
        "asymptotic_error_ratio": 15/(8*PI),
    }
    with (OUT/"constants.dat").open("w") as stream:
        stream.write("quantity value\n")
        for name,value in constants.items():
            stream.write(f"{name} {value:.16g}\n")
