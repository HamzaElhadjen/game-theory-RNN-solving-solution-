"""
bench_methodes.py - partie 2 : exécution de TOUTES les méthodes sur une liste de jeux,
jeu par jeu, avec temps et précision PAR JEU (utilisé par l'évaluation par familles
et par le sélecteur appris).

Cadre « en ligne » : les jeux arrivent un par un (pas de traitement par lot), comme
pour un utilisateur qui veut résoudre SON jeu. Toutes les méthodes sont mesurées de
la même façon, sur la même machine, un jeu à la fois.

Méthodes (toutes renvoient (p, q) ; « exact » = epsilon < 1e-6, gains ramenés dans [0, 1]) :
  Réseaux (partie 2/III)
    NashFormer        prédiction brute du NashFormer (T = 16), non certifiée
    NashFormer-C      NashFormer + certification (v1)
    NashNet-C         portefeuille NashFormer-grand / NashGNN + raffinement + certification (v2)
  Solveurs (partie 1)
    lemke_howson      Lemke-Howson, étiquette 0
    pns               Porter-Nudelman-Shoham (petits supports d'abord), limite de temps
    qre               homotopie logit-QRE + polissage
    optimisation      minimisation du regret, 10 départs
    hybride           portefeuille certifié écrit à la main (partie 1)
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import torch

import evaluate as ev
from certify import certify_plus
from model import normalize_game, refine_regret
from nash_solver import lemke_howson, pns, qre_homotopy, regret_minimization, solve

warnings.filterwarnings("ignore")

EXACT = 1e-6
SOLVEURS = ["lemke_howson", "pns", "qre", "optimisation", "hybride"]
RESEAUX = ["NashFormer", "NashFormer-C", "NashNet-C"]
# méthodes qui rendent un résultat vérifié (candidates du sélecteur)
CERTIFIEES = ["NashFormer-C", "NashNet-C"] + SOLVEURS


def _t(A, dev):
    return torch.tensor(A, dtype=torch.float32, device=dev)[None]


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def _pred(net, A, B, dev, T=16):
    with torch.no_grad():
        p, q = net(_t(A, dev), _t(B, dev), iters=T)[-1]
    return p[0].double().cpu().numpy(), q[0].double().cpu().numpy()


def _norm(p, q):
    p, q = np.clip(p, 0, None), np.clip(q, 0, None)
    return p / p.sum(), q / q.sum()


def resoudre(nom, A, B, nets, dev, refine_steps=300, pns_limite=1.0):
    """Applique la méthode `nom` au jeu (A, B). Renvoie (p, q). Peut lever une exception."""
    if nom == "lemke_howson":
        return lemke_howson(A, B, 0)
    if nom == "pns":
        sol = pns(A, B, time_limit=pns_limite)
        if sol is None:
            raise RuntimeError("PNS : pas de solution dans le temps imparti")
        return sol
    if nom == "qre":
        return qre_homotopy(A, B, time_limit=2.0)
    if nom == "optimisation":
        return regret_minimization(A, B, n_starts=10)
    if nom == "hybride":
        return solve(A, B, method="hybrid")
    if nom in ("NashFormer", "NashFormer-C"):
        p, q = _pred(nets["nf_hybrid"], A, B, dev)
        if nom == "NashFormer":
            return p, q
        return certify_plus(A, B, p, q)[:2]
    if nom == "NashNet-C":
        cands = [_pred(nets[k], A, B, dev) for k in ("nf_large", "gnn_large") if k in nets]
        p, q = min(cands, key=lambda pq: ev.eps(A, B, *pq))           # portefeuille (regret exact)
        An, Bn = normalize_game(_t(A, dev), _t(B, dev))
        p1, q1 = refine_regret(An, Bn, _t(p, dev), _t(q, dev), steps=refine_steps)
        p, q = _norm(p1[0].double().cpu().numpy(), q1[0].double().cpu().numpy())
        return certify_plus(A, B, p, q)[:2]
    raise ValueError(nom)


def disponibles(nets):
    """Méthodes utilisables selon les modèles présents."""
    out = []
    if "nf_hybrid" in nets:
        out += ["NashFormer", "NashFormer-C"]
    if "nf_large" in nets or "gnn_large" in nets:
        out.append("NashNet-C")
    return out + SOLVEURS


def executer(jeux, methodes, nets, dev, refine_steps=300, max_taille=None, verbose=False):
    """
    jeux : liste de (A, B) ; renvoie {méthode: {"eps": [...], "temps_ms": [...]}}.
    Échec (exception) -> eps = 1 (non résolu) et temps mesuré jusqu'à l'échec.
    max_taille : {méthode: n_max} pour sauter les méthodes trop lentes sur les grands jeux (eps = nan).
    """
    max_taille = max_taille or {}
    R = {m: {"eps": [], "temps_ms": []} for m in methodes}
    # échauffement GPU (la première inférence CUDA est lente)
    if nets and jeux:
        A, B = jeux[0]
        for net in nets.values():
            _pred(net, A, B, dev, 1)
    for A, B in jeux:
        n = max(A.shape)
        for m in methodes:
            if n > max_taille.get(m, 10 ** 9):
                R[m]["eps"].append(np.nan)
                R[m]["temps_ms"].append(np.nan)
                continue
            _sync(dev)
            t0 = time.perf_counter()
            try:
                p, q = resoudre(m, A, B, nets, dev, refine_steps)
                _sync(dev)
                dt = time.perf_counter() - t0
                e = ev.eps(A, B, *_norm(np.asarray(p, float), np.asarray(q, float)))
                if not np.isfinite(e):
                    e = 1.0
            except Exception:
                dt = time.perf_counter() - t0
                e = 1.0
            R[m]["eps"].append(float(e))
            R[m]["temps_ms"].append(1e3 * dt)
    if verbose:
        for m, r in R.items():
            e = np.array(r["eps"], float)
            print(f"    {m:14s} exact={np.nanmean(e < EXACT):5.0%}  eps={np.nanmean(e):.1e}  "
                  f"t={np.nanmean(r['temps_ms']):8.1f} ms", flush=True)
    return R


def charger_reseaux(runs, dev):
    import os
    ev.DEV = dev
    nets = {}
    for k in ("nf_hybrid", "nf_large", "gnn_large"):
        path = os.path.join(runs, f"{k}.pt")
        if os.path.exists(path):
            nets[k] = ev.load(path)
    return nets
