"""
evaluate_scaling.py - Passage à l'échelle : du 2x2 au 100x100, toutes méthodes (Parties I et II).

Méthodes comparées, sur les MÊMES jeux (familles mélangées) :
  partie 2 (réseaux)
    nf_hybrid      NashFormer entraîné sur 2..6 (modèle d'origine)
    nf_large       NashFormer affiné par curriculum SANS étiquettes sur de grands jeux
    gnn_large      NashGNN (couches échangeables, O(mn)) entraîné avec le même curriculum
    portefeuille   pour chaque jeu, la meilleure des prédictions ci-dessus (le regret se calcule
                   exactement : le choix ne demande aucune étiquette)
    portefeuille+R portefeuille + raffinement au test (descente du regret, en lot, GPU)
    NashNet-C      portefeuille+R puis certification exacte par la partie 1 (méthode finale)
  partie 1 (solveurs)
    lemke_howson, hybride (portefeuille certifié), qre (homotopie), optimisation (multi-départs)

Sortie : resultats/donnees/echelle.json   (figures : figures_scaling.py)
Usage  : python evaluate_scaling.py [--rapide] [--n 30] [--runs runs] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

import evaluate as ev
from certify import certify_plus
from model import get_device, normalize_game, refine_regret
from nash_solver import lemke_howson, qre_homotopy, regret_minimization, solve

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
from chemins import DONNEES as RES, FIGURES  # noqa: E402
NETS = ["nf_hybrid", "nf_large", "gnn_large"]


def timed(fn, games):
    """Applique fn à chaque jeu ; renvoie (liste d'epsilons, temps moyen par jeu en ms). Échec -> eps = nan."""
    e, t0 = [], time.perf_counter()
    for A, B in games:
        try:
            p, q = fn(A, B)
            e.append(ev.eps(A, B, p, q))
        except Exception:
            e.append(np.nan)
    return e, 1e3 * (time.perf_counter() - t0) / len(games)


def summary(e, t):
    e = np.array(e, float)
    ok = ~np.isnan(e)
    return {"eps": float(np.nanmean(e)) if ok.any() else None,
            "eps_median": float(np.nanmedian(e)) if ok.any() else None,
            "exact": float(np.mean(np.where(ok, e, 1.0) < 1e-6)), "solved@1e-3": float(np.mean(np.where(ok, e, 1.0) < 1e-3)),
            "time_ms": float(t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="jeux par taille")
    ap.add_argument("--sizes", default="2,3,4,6,8,12,16,24,32,48,64,100")
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--refine_steps", type=int, default=300)
    ap.add_argument("--rapide", action="store_true")
    a = ap.parse_args()
    if a.rapide:
        a.n, a.sizes, a.refine_steps = 4, "2,4,8,32,100", 100
    ev.DEV = dev = get_device(a.device)
    sizes = [int(s) for s in a.sizes.split(",")]
    nets = {k: ev.load(os.path.join(a.runs, f"{k}.pt")) for k in NETS if os.path.exists(os.path.join(a.runs, f"{k}.pt"))}
    print("[echelle] réseaux :", ", ".join(nets) or "aucun")
    out = {"tailles": sizes, "n_par_taille": a.n, "device": str(dev), "methodes": {}, "gagnant": {}}
    R = out["methodes"]

    def rec(name, n, e, t):
        R.setdefault(name, {})[str(n)] = summary(e, t)

    for n in sizes:
        games = [(A.astype(np.float64), B.astype(np.float64)) for A, B in ev.random_games(a.n, n, n, seed=5000 + n)]
        print(f"--- {n}x{n} ({len(games)} jeux) ---", flush=True)
        rec("uniforme", n, [ev.eps(A, B, np.ones(n) / n, np.ones(n) / n) for A, B in games], 0.0)

        # ---- réseaux (prédiction par lot) ----
        bs = max(1, min(len(games), 40000 // (n * n)))
        preds, times = {}, {}
        for k, net in nets.items():
            P, tt = [], 0.0
            for i in range(0, len(games), bs):
                ev.predict(net, games[i:i + 1], 16)  # échauffement
                pr, dt = ev.predict(net, games[i:i + bs], 16)
                P += pr
                tt += dt * len(pr)
            preds[k], times[k] = P, 1e3 * tt / len(games)
            rec(k, n, [ev.eps(g[0], g[1], *pq) for g, pq in zip(games, P)], times[k])
        if nets:
            # portefeuille : meilleure prédiction par jeu (regret calculable exactement, sans étiquette)
            E = np.array([[ev.eps(g[0], g[1], *preds[k][i]) for k in nets] for i, g in enumerate(games)])
            best = E.argmin(1)
            names = list(nets)
            out["gagnant"][str(n)] = {k: float(np.mean(best == j)) for j, k in enumerate(names)}
            port = [preds[names[best[i]]][i] for i in range(len(games))]
            t_port = sum(times.values())
            rec("portefeuille", n, E.min(1), t_port)
            # raffinement au test : descente du regret en lot (GPU)
            A_t = torch.tensor(np.stack([g[0] for g in games]), dtype=torch.float32, device=dev)
            B_t = torch.tensor(np.stack([g[1] for g in games]), dtype=torch.float32, device=dev)
            An, Bn = normalize_game(A_t, B_t)
            p0 = torch.tensor(np.stack([x[0] for x in port]), dtype=torch.float32, device=dev)
            q0 = torch.tensor(np.stack([x[1] for x in port]), dtype=torch.float32, device=dev)
            ev._sync()
            t0 = time.perf_counter()
            p1, q1 = refine_regret(An, Bn, p0, q0, steps=a.refine_steps)
            ev._sync()
            t_ref = 1e3 * (time.perf_counter() - t0) / len(games)
            ref = [(p1[i].double().cpu().numpy(), q1[i].double().cpu().numpy()) for i in range(len(games))]
            ref = [(p / p.sum(), q / q.sum()) for p, q in ref]
            rec("portefeuille+R", n, [ev.eps(g[0], g[1], *pq) for g, pq in zip(games, ref)], t_port + t_ref)
            # méthode finale : + certification exacte (partie 1)
            e, t0 = [], time.perf_counter()
            for g, (p, q) in zip(games, ref):
                p2, q2, *_ = certify_plus(g[0], g[1], p, q)
                e.append(ev.eps(g[0], g[1], p2, q2))
            rec("NashNet-C", n, e, t_port + t_ref + 1e3 * (time.perf_counter() - t0) / len(games))

        # ---- solveurs de la partie 1 ----
        rec("lemke_howson", n, *timed(lambda A, B: lemke_howson(A, B, 0), games))
        rec("partie1_hybride", n, *timed(lambda A, B: solve(A, B, method="hybrid"), games))
        sub = games if n <= 64 else games[:max(3, len(games) // 3)]
        rec("partie1_qre", n, *timed(lambda A, B: qre_homotopy(A, B), sub))
        sub = games if n <= 32 else games[:max(3, len(games) // 3)]
        rec("partie1_optimisation", n, *timed(lambda A, B: regret_minimization(A, B, n_starts=10), sub))

        for k, v in R.items():
            if str(n) in v:
                s = v[str(n)]
                print(f"  {k:22s} eps={s['eps'] if s['eps'] is None else round(s['eps'], 5)!s:>9} "
                      f"exact={s['exact']:.0%}  t={s['time_ms']:.1f} ms", flush=True)

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "echelle.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"[echelle] -> {os.path.join(RES, 'echelle.json')}")


if __name__ == "__main__":
    main()
