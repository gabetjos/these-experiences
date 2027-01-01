"""Comparer les résultats numériques sauvegardés aux valeurs du manuscrit."""
import argparse
from pathlib import Path
import numpy as np


def suivi(d):
    x = np.loadtxt(d / 'decrochages.csv', delimiter=',', skiprows=1, usecols=(1, 2, 3))
    np.testing.assert_allclose(x, [[200, 11, 5.5], [200, 4, 2.0]])


def transitions(d):
    x = np.load(d / 'figure_10_j_phase_transition.npz')
    erreurs = x['tau_md'] / x['rho']
    np.testing.assert_equal(erreurs.shape, (6, 7, 9, 100))
    nombres = (np.median(erreurs, axis=3) < .01).sum(axis=(1, 2))
    np.testing.assert_array_equal(nombres, [8, 9, 33, 32, 35, 33])


def projection(d):
    x = np.load(d / 'comparaison.npy')
    np.testing.assert_array_equal(x[..., 2].sum(0), [
        [4, 11, 4, 0, 30], [5, 26, 20, 21, 30], [4, 8, 18, 21, 25]])
    y = np.load(d / 'cent.npy')
    np.testing.assert_array_equal(y[..., 2].sum(1), [5, 8, 9, 9, 10])
    np.testing.assert_allclose(np.median(y[..., 0], axis=1),
                               [.0573, .1648, .0643, .0969, .0298], atol=.00005)


def multi(d):
    z = np.load(d / 'phase.npz')['mesures']
    np.testing.assert_array_equal((z[..., [0, 2]] <= .00125).sum((0, 1, 2)), [915, 1132])
    np.testing.assert_equal((z[..., 5] == 800).sum(), 356)
    m = np.load(d / 'L.npz')['mesures'].mean(1)
    np.testing.assert_allclose(np.sqrt(m[:, 3] / m[:, 4]),
                               [1.045, 1.010, 1.017, .990, 1.021, 1.006, .994], atol=.0005)


def rapprochement(d):
    x = np.load(d / 'rapprochement.npz')['erreurs']
    nombres = (x.max(-1) > 1).sum(-1)
    np.testing.assert_array_equal(nombres[0], [11, 47, 18, 0])
    np.testing.assert_equal(nombres[:, 3].sum(), 2)


def acquisition(d):
    for i in range(3):
        profil = np.load(d / f'profil_{i}.npz')
        x, r = profil['frequence'], profil['densite']
        np.testing.assert_allclose(r, r[::-1], atol=1e-12)
        np.testing.assert_allclose((x[1]-x[0])*r.sum(), 1, atol=1e-9)
        if i == 2:
            np.testing.assert_allclose((x[1]-x[0])*r[x > 0].sum(), .5, atol=1e-9)
            actif = r * profil['puissance'] > 1e-8
            np.testing.assert_equal(np.sum(np.diff(np.r_[0, actif, 0]) == 1), 2)
    for m, reference in [(100, [[1.68, 1.30], [2.27, 1.45], [1.76, 1.36]]),
                         (500, [[1.51, 1.15], [2.11, 1.29], [1.68, 1.21]])]:
        for i, valeurs in enumerate(reference):
            x = np.load(d / f'condition_{m}_{i}.npz')
            np.testing.assert_allclose([np.median(x[k]) for k in ('uniforme', 'optimise')],
                                       valeurs, atol=.005)


def homotopie(d):
    from tracer_homotopie import seuil
    x = np.load(d / 'cartes.npz')
    p = (x['essais'][..., :5] < .003**2).mean(axis=2)
    s = np.apply_along_axis(seuil, 1, p, x['snr'])
    np.testing.assert_allclose(s[3, [0, 2, 4]], [6, 2.87, -3.75], atol=.005)
    gains = s[:, [0, 2, 3]] - s[:, [4]]
    np.testing.assert_array_equal(np.isfinite(gains).sum(0), [12, 12, 9])
    np.testing.assert_allclose(np.nanmean(gains, 0), [5.39, 2.86, 18.35], atol=.005)


def sketch(d):
    x = np.load(d / 'concentration.npz')
    np.testing.assert_array_equal(x['m0'][:2], [100, 300])
    np.testing.assert_array_equal(x['successes'][:2], [82, 198])


if __name__ == '__main__':
    tests = {'suivi': suivi, 'II.2.8-9': transitions, 'projection': projection, 'multi': multi, 'II.6.4': sketch,
             'rapprochement': rapprochement, 'acquisition': acquisition, 'homotopie': homotopie}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lot', nargs='?', choices=[*tests, 'tout'], default='tout')
    parser.add_argument('--sortie', type=Path, default=Path(__file__).parent / 'resultats')
    args = parser.parse_args()
    for nom, test in tests.items():
        if args.lot in ('tout', nom):
            try:
                test(args.sortie / nom)
            except FileNotFoundError:
                parser.error(f'Calculer d’abord le lot {nom} dans {args.sortie}.')
            print(f'{nom} — valeurs de référence retrouvées')
