"""Reproduction des expériences numériques de la thèse de Joseph Gabet."""
import argparse
import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

RACINE = Path(__file__).resolve().parent
for cle in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[cle] = "1"
os.environ.update(MPLBACKEND="Agg", SOURCE_DATE_EPOCH="1795737600")

# Les deux cartes de transition sont calculées sur les mêmes tirages.
MONO = dict(zip(("II.1.1","II.2.1","II.2.4","II.2.6","II.2.7","II.2.8-9",
                 "II.2.10","II.2.11","II.2.12","II.2.13","temps","stress"),
                (1,2,6,8,9,10,12,13,14,15,104,106), strict=True))
AUTRES = ["projection", "multi", "rapprochement", "acquisition", "homotopie"]
LOTS = ["hilbert", "radial", *MONO, "II.6.3", "II.6.4", "suivi", *AUTRES]

def module(numero, partie="experiments"):
    prefixe = f"table_{numero-100:02d}" if numero > 100 else f"figure_{numero:02d}"
    fichiers = (RACINE / "mono" / partie).glob(prefixe + "_*.py")
    return min((f.stem for f in fichiers), key=len)

def mono(numero, dest, test):
    nom = module(numero)
    options = {"safe": True} if numero in (1,9,10,12,13,14,15) else {}
    if numero != 106:
        options["profile"] = "smoke" if test else "these"

    def calcul(suffixe="", autre=None, **kw):
        chemin = dest / (nom + suffixe + ".npz")
        code = import_module("mono.experiments." + (autre or nom))
        code.generate(chemin, force=True, **kw)
        return chemin

    donnees = [calcul(**options)]
    if numero == 12:
        donnees.append(calcul("_wide", wide=True, **options))
        if not test:
            calcul("_hypothesis_validation", autre=nom+"_hypothesis_validation")
    if numero > 100:
        from mono.tables.numerical import render
        for i in ([4, 5] if numero == 104 else [6]):
            render(i, donnees, dest / f"table_{i}.csv")
    else:
        for i in ([10,11] if numero == 10 else [numero]):
            trace = import_module("mono.plotting." + module(i,"plotting"))
            trace.plot(*donnees, dest / (module(i,"plotting")+".pdf"))

def executer(lot, dest, test):
    dest.mkdir(parents=True, exist_ok=True)
    def lancer(script, *args):
        subprocess.run([sys.executable, RACINE / script, *args], cwd=dest, check=True)
    if lot in AUTRES:
        lancer(lot+".py")
    elif lot in MONO:
        mono(MONO[lot], dest, test)
    elif lot == "hilbert":
        (dest / "figures").mkdir(exist_ok=True)
        for f in ("generate", "confluent_plot"):
            lancer("hilbert/"+f+".py")
    elif lot == "radial":
        for f, args in [("generate", []), ("li", ["--generate"]), ("gaussian", [])]:
            lancer("radial/scripts/"+f+".py", *args)
    elif lot == "II.6.3":
        from sketch.runtime import run
        param = json.loads((RACINE/"sketch/parametres.json").read_text())
        run(param, dest, 12345)
    elif lot == "II.6.4":
        lancer("sketch/en_ligne.py")
    elif lot == "suivi":
        lancer("suivi/dynamique.py")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lot", choices=LOTS+["tout"])
    parser.add_argument("--test", action="store_true", help="Calcul réduit du chapitre II.1 ou II.2")
    parser.add_argument("--sortie", type=Path, default=RACINE/"resultats")
    args = parser.parse_args()
    if args.test and args.lot not in MONO:
        parser.error("Le mode réduit est réservé aux expériences mono-snapshot.")
    for lot in LOTS if args.lot == "tout" else [args.lot]:
        print("Calcul de", lot, flush=True)
        executer(lot, args.sortie / (lot+"-test" if args.test else lot), args.test)

if __name__ == "__main__":
    main()
