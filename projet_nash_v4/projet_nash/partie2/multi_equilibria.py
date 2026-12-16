"""
multi_equilibria.py - Amélioration D : trouver PLUSIEURS équilibres d'un même jeu.

Idée : le NashFormer est une dynamique apprise  (p_t, q_t) -> (p_{t+1}, q_{t+1}).
Entraîné à partir de points de départ ALÉATOIRES (train.py --random_init), il
converge vers des équilibres différents selon le départ : en tirant K départs
aléatoires, on obtient un ÉCHANTILLONNEUR d'équilibres (modèle génératif
conditionné par le bruit initial). Chaque échantillon propose une famille de
supports (top-k pour chaque k) que la partie 1 certifie exactement ; on garde
TOUS les équilibres certifiés, sans doublons.

Références de comparaison (même budget K) :
  - partie 1 : minimisation du regret depuis K départs aléatoires (+ polissage) ;
  - Lemke-Howson depuis les m + n étiquettes (déterministe, au plus m + n chemins) ;
  - vérité terrain : énumération complète des supports (partie 1), exacte pour
    des jeux non dégénérés.
Mesure : rappel = part des équilibres du jeu retrouvés.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from scipy.optimize import minimize

from certify import candidate_supports
from games import label_game
from nash_solver import _objective, _polish, _scale, _softmax, solve_support, support_enumeration


def _add(eqs, p, q, tol=1e-4):
    if not any(np.abs(p - a).max() < tol and np.abs(q - b).max() < tol for a, b in eqs):
        eqs.append((np.asarray(p, float), np.asarray(q, float)))


def sample_equilibria(net, A, B, K=32, T=16, scale=3.0, seed=0, device="cpu"):
    """K départs aléatoires -> K prédictions -> certification -> équilibres distincts (ordre d'apparition)."""
    m, n = A.shape
    g = torch.Generator().manual_seed(seed)
    At = torch.tensor(A, dtype=torch.float32, device=device)[None].expand(K, m, n)
    Bt = torch.tensor(B, dtype=torch.float32, device=device)[None].expand(K, m, n)
    init = (scale * torch.randn(K, m, generator=g), scale * torch.randn(K, n, generator=g))
    init = (init[0].to(device), init[1].to(device))
    with torch.no_grad():
        P, Q = net(At, Bt, iters=T, init=init)[-1]
    P, Q = P.double().cpu().numpy(), Q.double().cpu().numpy()
    A_ = np.asarray(A, float)
    B_ = np.asarray(B, float)
    s = max(np.ptp(A_), np.ptp(B_), 1e-12)
    found, hist, vus, supports_vus = [], [], [], set()
    for k in range(K):
        # chaque échantillon PROPOSE une famille de supports (top-k pour tout k, 3 classements) ;
        # on les certifie TOUS (et pas seulement le premier) : un même échantillon peut révéler
        # plusieurs équilibres, y compris les équilibres mixtes « instables » que la dynamique évite.
        if not any(np.abs(P[k] - a).max() < 1e-3 and np.abs(Q[k] - b).max() < 1e-3 for a, b in vus):
            vus.append((P[k], Q[k]))
            for S1, S2 in candidate_supports(A_ / s, B_ / s, P[k], Q[k]):
                if (S1, S2) in supports_vus:
                    continue
                supports_vus.add((S1, S2))
                sol = solve_support(A_ / s, B_ / s, list(S1), list(S2), 1e-7)
                if sol is not None:
                    _add(found, *sol)
        hist.append(len(found))          # nombre d'équilibres distincts après k+1 échantillons
    return found, hist


def regret_multistart(A, B, K=32, seed=0):
    """partie 1 : K départs aléatoires de la minimisation du regret, polissage, équilibres distincts."""
    A_, B_, _ = _scale(np.asarray(A, float), np.asarray(B, float))
    m, n = A_.shape
    rng = np.random.default_rng(seed)
    found, hist = [], []
    for _ in range(K):
        res = minimize(_objective, rng.normal(scale=2.0, size=m + n), args=(A_, B_, m), jac=True,
                       method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-12})
        sol = _polish(A_, B_, _softmax(res.x[:m]), _softmax(res.x[m:]), 1e-7)
        if sol is not None:
            _add(found, *sol)
        hist.append(len(found))
    return found, hist


def recall(found, truth, tol=1e-4):
    if not truth:
        return 1.0
    return float(np.mean([any(np.abs(p - a).max() < tol and np.abs(q - b).max() < tol for a, b in found)
                          for p, q in truth]))


def benchmark(net, sizes=(2, 3, 4, 5, 6), n_games=40, K=32, seed=0, device="cpu", families=None):
    """
    Pour des jeux ayant AU MOINS 2 équilibres : rappel moyen en fonction du nombre
    d'échantillons k = 1..K, pour l'échantillonneur neuronal et la partie 1 (multi-départs),
    et rappel de Lemke-Howson (toutes étiquettes). Renvoie un dict JSON-sérialisable.
    """
    from games import sample_game, FAMILIES
    fams = families or ["uniform", "gaussian", "covariant", "coordination"]
    rng = np.random.default_rng(seed)
    out = {"K": K, "tailles": {}, "exemples": []}
    for n in sizes:
        R_net, R_opt, R_un, R_lh, n_eq, t_net, t_opt = [], [], [], [], [], 0.0, 0.0
        tries = 0
        while len(R_net) < n_games and tries < 50 * n_games:
            tries += 1
            A, B = sample_game(n, n, fams[rng.integers(len(fams))], rng)
            truth = support_enumeration(A, B)
            if len(truth) < 2:
                continue
            t0 = time.perf_counter()
            f_net, h_net = sample_equilibria(net, A, B, K=K, seed=int(rng.integers(1 << 30)), device=device)
            t_net += time.perf_counter() - t0
            t0 = time.perf_counter()
            f_opt, h_opt = regret_multistart(A, B, K=K, seed=int(rng.integers(1 << 30)))
            t_opt += time.perf_counter() - t0
            # rappel après k échantillons (courbe) : on rejoue l'ordre d'apparition
            R_net.append([recall(f_net[:h_net[k]], truth) for k in range(K)])
            R_opt.append([recall(f_opt[:h_opt[k]], truth) for k in range(K)])
            R_un.append([recall(f_net[:h_net[k]] + f_opt[:h_opt[k]], truth) for k in range(K)])
            R_lh.append(recall(label_game(A, B, max_eq=100), truth))
            n_eq.append(len(truth))
            if len(out["exemples"]) < 3 and n == 3 and len(truth) >= 3:
                out["exemples"].append({"A": A.tolist(), "B": B.tolist(),
                                        "vrais": [[p.tolist(), q.tolist()] for p, q in truth],
                                        "reseau": [[p.tolist(), q.tolist()] for p, q in f_net]})
        if not R_net:
            continue
        out["tailles"][str(n)] = {
            "jeux": len(R_net), "equilibres_moyen": float(np.mean(n_eq)),
            "rappel_reseau": np.mean(R_net, 0).tolist(), "rappel_partie1": np.mean(R_opt, 0).tolist(),
            "rappel_union": np.mean(R_un, 0).tolist(),
            "rappel_lemke_howson": float(np.mean(R_lh)),
            "temps_reseau_ms": 1e3 * t_net / len(R_net), "temps_partie1_ms": 1e3 * t_opt / len(R_net)}
        s = out["tailles"][str(n)]
        print(f"  {n}x{n} : {s['jeux']} jeux, {s['equilibres_moyen']:.1f} éq. en moyenne | rappel (K={K}) "
              f"réseau {s['rappel_reseau'][-1]:.0%}, partie 1 {s['rappel_partie1'][-1]:.0%}, "
              f"Lemke-Howson {s['rappel_lemke_howson']:.0%}", flush=True)
    return out


def benchmark_grands(net, sizes=(8, 16, 32, 64, 100), n_games=5, K=16, seed=0, device="cpu", families=None):
    """
    Grands jeux (jusqu'à 100x100) : l'énumération complète est impossible, il n'y a donc pas de vérité terrain.
    On compare le NOMBRE d'équilibres distincts certifiés (tous exacts) trouvés avec K échantillons
    par le réseau et par la partie 1 (regret multi-départs), et leurs temps.
    """
    from games import sample_game
    fams = families or ["uniform", "gaussian", "covariant", "coordination"]
    rng = np.random.default_rng(seed + 1)
    out = {"K": K, "tailles": {}}
    for n in sizes:
        N_net, N_opt, N_un, t_net, t_opt = [], [], [], 0.0, 0.0
        for _ in range(n_games):
            A, B = sample_game(n, n, fams[rng.integers(len(fams))], rng)
            t0 = time.perf_counter()
            f_net, _ = sample_equilibria(net, A, B, K=K, seed=int(rng.integers(1 << 30)), device=device)
            t_net += time.perf_counter() - t0
            t0 = time.perf_counter()
            f_opt, _ = regret_multistart(A, B, K=K, seed=int(rng.integers(1 << 30)))
            t_opt += time.perf_counter() - t0
            union = list(f_net)
            for p, q in f_opt:
                _add(union, p, q)
            N_net.append(len(f_net))
            N_opt.append(len(f_opt))
            N_un.append(len(union))
        out["tailles"][str(n)] = {"jeux": n_games, "eq_reseau": float(np.mean(N_net)), "eq_partie1": float(np.mean(N_opt)),
                                  "eq_union": float(np.mean(N_un)),
                                  "temps_reseau_ms": 1e3 * t_net / n_games, "temps_partie1_ms": 1e3 * t_opt / n_games}
        s = out["tailles"][str(n)]
        print(f"  {n}x{n} : équilibres distincts certifiés (K={K}) réseau {s['eq_reseau']:.1f} "
              f"({s['temps_reseau_ms']:.0f} ms), partie 1 {s['eq_partie1']:.1f} ({s['temps_partie1_ms']:.0f} ms), "
              f"union {s['eq_union']:.1f}", flush=True)
    return out
