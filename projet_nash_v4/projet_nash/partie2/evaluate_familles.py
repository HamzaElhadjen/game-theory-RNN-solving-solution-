"""
evaluate_familles.py - partie 2.1 : généralisation à des familles de jeux structurés (GAMUT).

Pour chaque famille de gamut.py et chaque taille, on génère des jeux et on applique
TOUTES les méthodes (bench_methodes.py), un jeu à la fois. On garde le détail PAR JEU
(précision, temps, caractéristiques du jeu) : ces données servent aussi à entraîner
le sélecteur appris (selecteur.py).

Sortie : resultats/donnees/familles.json
Tailles : du 2x2 au 100x100 (comme le banc d'essai d'échelle de la partie 2).
Usage  : python evaluate_familles.py [--rapide] [--n 15] [--n_grand 8] [--tailles 2,4,8,16,32,64,100] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import bench_methodes as bm
import gamut
from model import get_device
from selecteur import caracteristiques

HERE = os.path.dirname(os.path.abspath(__file__))
from chemins import DONNEES as RES, FIGURES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15, help="jeux par (famille, taille)")
    ap.add_argument("--n_grand", type=int, default=8, help="jeux par famille pour les tailles > 64 (plus lentes)")
    ap.add_argument("--tailles", default="2,4,8,16,32,64,100")
    ap.add_argument("--familles", default=",".join(gamut.FAMILLES))
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rapide", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(RES, "familles.json"))
    a = ap.parse_args()
    if a.rapide:
        a.n, a.n_grand, a.tailles = 2, 2, "2,8,32,100"
    dev = get_device(a.device)
    nets = bm.charger_reseaux(a.runs, dev)
    methodes = bm.disponibles(nets)
    tailles = [int(s) for s in a.tailles.split(",")]
    familles = a.familles.split(",")
    # l'optimisation multi-départs devient très lente et échoue presque toujours au-delà de 32
    max_taille = {"optimisation": 32}
    print(f"[familles] réseaux : {', '.join(nets) or 'aucun'} | méthodes : {', '.join(methodes)}")
    print(f"[familles] {len(familles)} familles x {len(tailles)} tailles x {a.n} jeux", flush=True)

    jeux_rec, t_start = [], time.time()
    for s in tailles:
        for f in familles:
            print(f"--- {f} {s}x{s} ---", flush=True)
            G = gamut.jeux(f, a.n if s <= 64 else a.n_grand, s, seed=a.seed)
            R = bm.executer(G, methodes, nets, dev, max_taille=max_taille, verbose=True)
            for i, (A, B) in enumerate(G):
                t0 = time.perf_counter()
                x = caracteristiques(A, B)
                tc = 1e3 * (time.perf_counter() - t0)
                jeux_rec.append({"famille": f, "taille": s, "carac": x, "temps_carac_ms": tc,
                                 "eps": {m: R[m]["eps"][i] for m in methodes},
                                 "temps_ms": {m: R[m]["temps_ms"][i] for m in methodes}})
        print(f"[familles] {s}x{s} terminé ({(time.time() - t_start) / 60:.1f} min)", flush=True)

    # résumé : % exacts et temps moyen par (famille, taille, méthode)
    resume = {}
    for f in familles:
        for s in tailles:
            sub = [r for r in jeux_rec if r["famille"] == f and r["taille"] == s]
            for m in methodes:
                e = np.array([r["eps"][m] for r in sub], float)
                t = np.array([r["temps_ms"][m] for r in sub], float)
                if np.isnan(e).all():
                    continue
                resume.setdefault(f, {}).setdefault(str(s), {})[m] = {
                    "exact": float(np.nanmean(e < bm.EXACT)), "eps": float(np.nanmean(e)),
                    "temps_ms": float(np.nanmean(t))}
    out = {"config": {"n": a.n, "n_grand": a.n_grand, "tailles": tailles, "familles": familles, "methodes": methodes,
                      "vue_entrainement": {f: gamut.FAMILLES[f] for f in familles}, "device": str(dev),
                      "seuil_exact": bm.EXACT},
           "resume": resume, "jeux": jeux_rec}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    print(f"[familles] -> {a.out}  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
