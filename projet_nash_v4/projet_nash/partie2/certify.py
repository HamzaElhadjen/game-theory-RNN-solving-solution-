"""
certify.py - Contribution « neuro-symbolique » : le réseau propose, la partie 1 certifie.

Idée : la difficulté de l'énumération de supports (partie 1) est le NOMBRE de
couples de supports à essayer (C(m+n, m) - 1, exponentiel). Le réseau, lui, donne
en une passe une stratégie approchée (p, q) dont les grandes probabilités
indiquent le support probable. On classe donc les actions par probabilité
prédite (et par gain face à la stratégie prédite de l'adversaire) et on essaie
uniquement les supports « top-k » (k = 1..min(m, n)) : chaque essai est la
résolution d'un petit système linéaire d'indifférence (partie 1), suivie de la
vérification qu'aucune déviation n'est profitable.

Résultat : soit un équilibre EXACT (regret ~1e-15, certifié), obtenu après
quelques systèmes linéaires au lieu d'une énumération exponentielle, soit
(échec) on garde la prédiction approchée du réseau.
"""
from __future__ import annotations

import numpy as np

from games import nash_error  # noqa: F401  (réexport)
from nash_solver import solve_support


def candidate_supports(A, B, p, q, max_cands=None):
    m, n = A.shape
    Aq, BTp = A @ q, B.T @ p
    rankings = [
        (np.argsort(-p), np.argsort(-q)),            # probabilités prédites
        (np.argsort(-Aq), np.argsort(-BTp)),         # meilleures réponses à la prédiction
        (np.argsort(-(p + 1e-3 * Aq / (np.ptp(Aq) + 1e-12))),
         np.argsort(-(q + 1e-3 * BTp / (np.ptp(BTp) + 1e-12)))),
    ]
    seen, cands = set(), []
    # ordre : taille de support la plus probable d'abord (nb d'actions avec p > 5 %)
    k0 = int(np.clip(round(0.5 * ((p > 0.05).sum() + (q > 0.05).sum())), 1, min(m, n)))
    ks = sorted(range(1, min(m, n) + 1), key=lambda k: abs(k - k0))
    for k in ks:
        for r, c in rankings:
            for k2 in (k,):  # jeux non dégénérés : |S1| = |S2|
                key = (tuple(sorted(r[:k])), tuple(sorted(c[:k2])))
                if key not in seen:
                    seen.add(key)
                    cands.append(key)
    return cands[:max_cands] if max_cands else cands


def certify(A, B, p, q, tol=1e-7):
    """Renvoie (p*, q*, nb_essais) si un équilibre exact est trouvé, sinon (p, q, nb_essais)."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    s = max(np.ptp(A), np.ptp(B), 1e-12)
    A, B = A / s, B / s
    cands = candidate_supports(A, B, p, q)
    for t, (S1, S2) in enumerate(cands, 1):
        sol = solve_support(A, B, list(S1), list(S2), tol)
        if sol is not None:
            return sol[0], sol[1], t, True
    return p, q, len(cands), False


def certify_plus(A, B, p, q, tol=1e-7, maxiter=300):
    """
    Version complète (méthode finale) :
      1. supports top-k proposés par le réseau (ci-dessus) ;
      2. sinon, le réseau sert de POINT DE DÉPART à l'optimiseur de la partie 1
         (L-BFGS sur la fonction de regret au carré, paramétrage softmax),
         puis « polissage » exact sur le support lu (partie 1), puis de
         nouveau supports top-k depuis la solution raffinée.
    Renvoie (p, q, nb_systèmes_essayés, certifié, étape) avec étape ∈ {1, 2}.
    """
    import nash_solver as ns
    from scipy.optimize import minimize

    p1, q1, k1, ok = certify(A, B, p, q, tol)
    if ok:
        return p1, q1, k1, True, 1
    A_ = np.asarray(A, float)
    B_ = np.asarray(B, float)
    s = max(np.ptp(A_), np.ptp(B_), 1e-12)
    A_, B_ = A_ / s, B_ / s
    m = A_.shape[0]
    z0 = np.r_[np.log(np.clip(p, 1e-9, None)), np.log(np.clip(q, 1e-9, None))]
    res = minimize(ns._objective, z0, args=(A_, B_, m), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-12})
    p2, q2 = ns._softmax(res.x[:m]), ns._softmax(res.x[m:])
    sol = ns._polish(A_, B_, p2, q2, tol)
    if sol is not None:
        return sol[0], sol[1], k1 + 5, True, 2
    p3, q3, k3, ok = certify(A, B, p2, q2, tol)
    if ok:
        return p3, q3, k1 + 5 + k3, True, 2
    return p2, q2, k1 + 5 + k3, False, 2
