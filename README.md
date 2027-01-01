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
| `suivi` | Suivi dynamique à 40 et 200 itérations, avec mesure du décrochage | Erreurs individuelles, borne de Cramér–Rao, figures et tableau CSV |
| `projection` | Projection variable et parcimonie, 30 essais à 16 composantes et 50 à 100 composantes | Figure, tableaux NumPy et statistiques dans le terminal |
| `multi` | Raffinement multi-snapshot, précision et transition de phase | Quatre figures et mesures par essai |
| `rapprochement` | Stabilité des descentes pour des sources proches | Figure et erreurs individuelles |
| `acquisition` | Optimisation des densités et conditionnement pour 100 et 500 mesures | Deux figures, profils et distributions |
| `homotopie` | Compensation spectrale, transitions de phase et précision | Cinq figures, essais, seuils et quartiles du conditionnement |

## Retrouver un résultat du manuscrit

Les identifiants commençant par II correspondent directement aux figures. Pour les autres résultats, utiliser la colonne « Lot » avec `python reproduire.py`.

| Figure ou tableau | Lot | Résultat à consulter |
|---|---|---|
| Figure I.3.9 et annexe B | `hilbert` | `confluent_*.dat`, `bound_*.dat` et tables de comparaison dans `figures/` |
| Figures I.4.9 et I.4.10, C.1 et C.2 | `radial` | Coût en dimension 8, bornes et observations, comparaisons avec Li et profil gaussien |
| Tableaux II.2.4 et II.2.5 | `temps` | `table_4.csv` et `table_5.csv` |
| Tableau II.2.6 | `stress` | `table_6.csv` |
| Figure II.3.2 et tableau II.3.1 | `projection` | `comparaison.npy` et `cent.npy` |
| Figures II.4.1 à II.4.4 | `multi` | `largeur.npz`, `snr.npz`, `L.npz`, `phase.npz` |
| Figure II.7.1 | `rapprochement` | `rapprochement.npz` |
| Figures II.7.2 et II.7.3, tableau II.7.1 | `suivi` | `suivi_200.pdf`, `suivi_40.pdf` et `decrochages.csv` |
| Figures III.2.1 et III.2.2 | `acquisition` | `profil_*.npz` et `condition_*.npz` |
| Figures III.3.3 à III.3.7 et tableau III.3.1 | `homotopie` | `cartes.npz`, `seuils.csv`, erreurs par scénario et `conditionnement.csv` |

La commande suivante recalcule les cartes des figures II.2.8 et II.2.9 sur quatre processus sous Linux ou macOS.

```bash
SINGLE_SNAPSHOT_WORKERS=4 python reproduire.py II.2.8-9
```

## Lire les résultats

Pour `acquisition`, le programme linéaire est résolu avec HiGHS. Pour chaque spectre pair, la moyenne de la densité optimale et de sa réflexion fournit une solution optimale symétrique. La figure III.2.1 représente le produit de la densité par le spectre de puissance. La figure III.2.2 mesure le conditionnement de la matrice de Vandermonde dont chaque ligne est pondérée par la valeur du spectre de puissance à la fréquence correspondante.

Les graines des simulations sont fixées dans les scripts. Les temps dépendent du processeur et de la bibliothèque d’algèbre linéaire. Pour conserver également les statistiques affichées dans le terminal, on peut par exemple lancer `python reproduire.py multi > multi.log`. Les fichiers NumPy se lisent avec `numpy.load`. Les schémas explicatifs et les tracés analytiques du manuscrit sont hors du périmètre des simulations.

## Contrôler les calculs

Après les simulations, `python controler_resultats.py` compare des valeurs clés aux nombres du manuscrit pour huit lots. Chaque lot peut aussi être contrôlé séparément. Par exemple, pour vérifier les taux de succès du raffinement et les rapports entre RMSE et CRB, exécuter

```bash
python reproduire.py multi
python controler_resultats.py multi
```

Les autres lots contrôlés sont `suivi`, `II.2.8-9`, `projection`, `II.6.4`, `rapprochement`, `acquisition` et `homotopie`. En cas de répertoire personnalisé, transmettre le même argument `--sortie` aux deux commandes. Un écart interrompt la vérification avec les valeurs obtenues et attendues.


La commande `python verifier.py` contrôle les dérivées par différences finies, les distances après permutation et repliement périodique ainsi que le lien entre le spectre du gramien et le conditionnement de la matrice de mesure.


La commande `python reproduire.py II.2.1 --test` vérifie rapidement le fonctionnement de la chaîne de calcul. Le mode réduit des lots mono-snapshot écrit dans un dossier distinct portant le suffixe `-test`. Pour comparer les résultats à ceux de la thèse, utiliser le mode complet, actif par défaut. Les simulations de Monte-Carlo peuvent être longues.

Les fichiers `.dat` de la partie I comportent une ligne d’en-tête et une colonne par grandeur. Les données des chapitres II.1 et II.2 sont enregistrées au format NumPy avec leurs paramètres au format JSON. Le calcul du suivi compare les mises à jour vectorisées à des itérations individuelles avant de lancer les trajectoires. Les deux variantes à 40 itérations utilisent les mêmes observations et les mêmes initialisations.

Chaque processus de calcul utilise un seul fil pour les opérations d’algèbre linéaire. Les temps dépendent du processeur et de la bibliothèque d’algèbre linéaire. Sur les cartes de transition, les écarts d’arrondi peuvent conduire des itérations vers des bassins différents. Pour les figures II.2.8 et II.2.9, le contrôle porte sur le nombre de configurations dont l’erreur médiane est inférieure à 1 % de l’échelle de résolution, pour chacune des six méthodes.
