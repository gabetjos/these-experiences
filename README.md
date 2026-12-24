# Déconvolution de Diracs dans le domaine de Fourier

Ce dépôt accompagne la thèse de doctorat de **Joseph Gabet**. Les commandes ci-dessous recalculent les résultats numériques à partir des modèles, des paramètres et des lois de tirage décrits dans la thèse. Les numéros de figure suivent le manuscrit.

## Installation

Avec Python 3.12, depuis la racine du dépôt, créer un environnement isolé et installer les dépendances.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Sous Windows, activer l’environnement avec `.venv\Scripts\Activate.ps1` dans PowerShell.

## Reproduire une expérience

Pour retrouver les deux panneaux de la figure II.6.4, exécuter

```bash
python reproduire.py II.6.4
```

Le dossier `resultats/II.6.4/` contient les deux graphiques au format PDF, les maxima des erreurs du sketch et les trajectoires des erreurs de la descente. Pour le panneau gauche, le maximum porte sur tous les entiers de la taille initiale à 20 000. Sur 200 réalisations, on obtient 82 succès pour 100 observations initiales et 198 pour 300. Le seuil théorique vaut 1 272.

Remplacer `II.6.4` par l’identifiant souhaité dans le tableau. La commande `python reproduire.py tout` exécute les lots du tableau. Pour conserver plusieurs exécutions, préciser un répertoire distinct avec `--sortie chemin`. Une nouvelle exécution dans le même répertoire remplace les résultats du lot.

| Identifiant | Expérience | Sorties |
|---|---|---|
| `hilbert` | Matrices confluentes, profils de poids, variation, largeur de bande, interpolation et comparaison rationnelle | Tables numériques dans `figures/` |
| `radial` | Passe-bas en dimensions 1 à 4, coût radial en dimension 8, disque et gaussienne | Tables numériques |
| `II.1.1` | Raffinement de TLS-ESPRIT par la PGD diagonale | Données et figure |
| `II.2.1` | Courbure de Gauss–Newton | Données et figure |
| `II.2.4` | Fonction de perte à amplitudes fixées | Données et figure |
| `II.2.6` | Régions de contraction | Données et figure |
| `II.2.7` | Raffinement de Root-MUSIC | Données et figure |
| `II.2.8-9` | Précision et comparaison des méthodes sur les mêmes tirages | Données et deux figures |
| `II.2.10` | Stabilité en fonction de la séparation et contrôle des hypothèses | Données et figure |
| `temps` | Temps, itérations et surcoût de la correction | Mesures appariées et deux fichiers CSV |
| `II.2.11` | Dynamique des amplitudes | Données et figure |
| `II.2.12` | Sources parasites | Données et figure |
| `stress` | Excursions de quatre sources avec et sans correction | Données et tableau CSV |
| `II.2.13` | Coupe du bassin d’attraction | Données et figure |
| `II.6.3` | Précision et durée de l’apprentissage de mélanges | Mesures CSV et figure |
| `II.6.4` | Concentration uniforme et convergence en ligne | Données et deux figures |
| `suivi` | Suivi dynamique à 40 et 200 itérations, avec mesure du décrochage | Erreurs individuelles, borne de Cramér–Rao, figures et effectifs dans le terminal |
| `projection` | Projection variable et parcimonie, 30 essais à 16 composantes et 50 à 100 composantes | Figure, tableaux NumPy et statistiques dans le terminal |
| `multi` | Raffinement multi-snapshot, précision et transition de phase | Quatre figures et mesures par essai |
| `rapprochement` | Stabilité des descentes pour des sources proches | Figure et erreurs individuelles |
| `acquisition` | Optimisation des densités et conditionnement pour 100 et 500 mesures | Deux figures, profils et distributions |
| `homotopie` | Compensation spectrale, transitions de phase et précision | Cinq figures, essais, seuils et quartiles du conditionnement |

## Lire les résultats

Les lots `projection`, `multi`, `rapprochement` et les simulations de `homotopie` sont des réimplémentations des protocoles de la thèse. Les autres lots reprennent les programmes de calcul disponibles, adaptés à une exécution autonome. Pour `acquisition`, le programme linéaire est résolu avec HiGHS. La matrice de mesure utilise la racine carrée de la pondération spectrale du grammien.

Les graines des simulations sont fixées dans les scripts. Les temps dépendent du processeur et de la bibliothèque d’algèbre linéaire. Pour conserver également les statistiques affichées dans le terminal, on peut par exemple lancer `python reproduire.py multi > multi.log`. Les fichiers NumPy se lisent avec `numpy.load`. Les schémas explicatifs et les tracés analytiques du manuscrit sont hors du périmètre des simulations.

## Contrôler les calculs

La commande `python verifier.py` contrôle les dérivées par différences finies, les distances après permutation et repliement périodique ainsi que le lien entre le spectre du grammien et le conditionnement de la matrice de mesure.


La commande `python reproduire.py II.2.1 --test` vérifie rapidement le fonctionnement de la chaîne de calcul. Le mode réduit des lots mono-snapshot écrit dans un dossier distinct portant le suffixe `-test`. Pour comparer les résultats à ceux de la thèse, utiliser le mode complet, actif par défaut. Les simulations de Monte-Carlo peuvent être longues.

Les fichiers `.dat` de la partie I comportent une ligne d’en-tête et une colonne par grandeur. Les données des chapitres II.1 et II.2 sont enregistrées au format NumPy avec leurs paramètres au format JSON. Le calcul du suivi compare les mises à jour vectorisées à des itérations individuelles avant de lancer les trajectoires. Les deux variantes à 40 itérations utilisent les mêmes observations et les mêmes initialisations.

Les calculs algébriques s’effectuent sur un seul fil. Les temps dépendent du processeur et de la bibliothèque d’algèbre linéaire. Les écarts d’arrondi peuvent modifier les derniers chiffres ou le franchissement d’un seuil.
