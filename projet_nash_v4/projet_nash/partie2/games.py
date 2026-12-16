"""
games.py - partie 2 : génération du jeu de données (matrices de gains -> équilibres).

Familles de jeux (inspirées de GAMUT, Nudelman et al. 2004) :
    uniform     gains i.i.d. U[-1, 1]                       (jeu général)
    gaussian    gains i.i.d. N(0, 1)
    covariant   (A_ij, B_ij) gaussiens de corrélation rho ∈ [-1, 1]
                (rho = -1 : somme nulle, rho = 1 : jeu de coordination pure)
    zerosum     B = -A, équilibre exact par programmation linéaire
    coordination / dominance : jeux structurés (support pur)
    classic     jeux célèbres à équilibres connus (dilemme du prisonnier,
                pierre-feuille-ciseaux, jeu de Shapley, ...)

Étiquettes (« outputs ») : l'ensemble des équilibres distincts trouvés par
Lemke-Howson (partie 1) lancé depuis les m+n étiquettes initiales, ou la
solution du programme linéaire pour les jeux à somme nulle. Un jeu peut avoir
plusieurs équilibres : on les garde tous (perte « ensembliste », voir model.py).
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "partie1"))  # solveur de la partie 1
from nash_solver import lemke_howson, nash_error  # noqa: E402  (solveur de la partie 1)

FAMILIES = ["uniform", "gaussian", "covariant", "zerosum", "coordination", "dominance"]


# --------------------------------------------------------------------------- #
# Jeux classiques à équilibres connus (matrices A, B ; équilibres analytiques)
# --------------------------------------------------------------------------- #
def classic_games():
    G = {}
    G["dilemme_prisonnier"] = (np.array([[-1, -3], [0, -2]]), np.array([[-1, 0], [-3, -2]]),
                               [([0, 1], [0, 1])])
    G["pile_ou_face"] = (np.array([[1, -1], [-1, 1]]), np.array([[-1, 1], [1, -1]]),
                         [([.5, .5], [.5, .5])])
    G["bataille_sexes"] = (np.array([[3, 0], [0, 2]]), np.array([[2, 0], [0, 3]]),
                           [([1, 0], [1, 0]), ([0, 1], [0, 1]), ([.6, .4], [.4, .6])])
    G["poule_mouillee"] = (np.array([[0, -1], [1, -10]]), np.array([[0, 1], [-1, -10]]),
                           [([0, 1], [1, 0]), ([1, 0], [0, 1]), ([.9, .1], [.9, .1])])
    G["chasse_cerf"] = (np.array([[4, 1], [3, 2]]), np.array([[4, 3], [1, 2]]),
                        [([1, 0], [1, 0]), ([0, 1], [0, 1]), ([.5, .5], [.5, .5])])
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    G["pierre_feuille_ciseaux"] = (rps, -rps, [([1 / 3] * 3, [1 / 3] * 3)])
    G["shapley"] = (np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0]]), np.array([[0, 2, 1], [1, 0, 2], [2, 1, 0]]),
                    [([1 / 3] * 3, [1 / 3] * 3)])
    rpsls = np.array([[0, -1, 1, 1, -1], [1, 0, -1, -1, 1], [-1, 1, 0, 1, -1],
                      [-1, 1, -1, 0, 1], [1, -1, 1, -1, 0]])
    G["pfc_lezard_spock"] = (rpsls, -rpsls, [([.2] * 5, [.2] * 5)])
    # Jeu de Colonel Blotto simplifié et jeu de pièces 3x3 (somme nulle) : équilibre par LP
    G["morra_2doigts"] = (np.array([[0, 2, -3, 0], [-2, 0, 0, 3], [3, 0, 0, -4], [0, -3, 4, 0]]), None, None)
    out = {}
    for k, (A, B, eqs) in G.items():
        A = np.asarray(A, float)
        B = -A if B is None else np.asarray(B, float)
        if eqs is None:
            p, q = solve_zero_sum(A)
            eqs = [(p, q)]
        eqs = [(np.asarray(p, float), np.asarray(q, float)) for p, q in eqs]
        for p, q in eqs:
            assert nash_error(A, B, p, q) < 1e-6, k
        out[k] = (A, B, eqs)
    return out


# --------------------------------------------------------------------------- #
# Générateurs
# --------------------------------------------------------------------------- #
def sample_game(m, n, family, rng):
    if family == "uniform":
        A, B = rng.uniform(-1, 1, (m, n)), rng.uniform(-1, 1, (m, n))
    elif family == "gaussian":
        A, B = rng.normal(size=(m, n)), rng.normal(size=(m, n))
    elif family == "covariant":
        rho = rng.uniform(-1, 1)
        X, Y = rng.normal(size=(m, n)), rng.normal(size=(m, n))
        A, B = X, rho * X + np.sqrt(1 - rho ** 2) * Y
    elif family == "zerosum":
        A = rng.uniform(-1, 1, (m, n))
        B = -A
    elif family == "coordination":
        A = rng.uniform(-1, 1, (m, n)) * 0.3
        k = min(m, n)
        perm_r, perm_c = rng.permutation(m)[:k], rng.permutation(n)[:k]
        A[perm_r, perm_c] += rng.uniform(0.5, 1.5, k)
        B = A + 0.3 * rng.uniform(-1, 1, (m, n))
    elif family == "dominance":
        # gains quasi-additifs : stratégies dominantes, équilibre (souvent) pur
        A = rng.normal(size=(m, 1)) + 0.3 * rng.normal(size=(m, n))
        B = rng.normal(size=(1, n)) + 0.3 * rng.normal(size=(m, n))
    else:
        raise ValueError(family)
    return A, B


def solve_zero_sum(A):
    """Jeu à somme nulle : max_p min_j (p^T A)_j par programmation linéaire (exact)."""
    m, n = A.shape
    # variables (p, v) ; max v  s.c.  A^T p >= v, sum p = 1, p >= 0
    c = np.r_[np.zeros(m), -1.0]
    res = linprog(c, A_ub=np.c_[-A.T, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0],
                  bounds=[(0, None)] * m + [(None, None)], method="highs")
    p = np.clip(res.x[:m], 0, None)
    c2 = np.r_[np.zeros(n), 1.0]
    res2 = linprog(c2, A_ub=np.c_[A, -np.ones(m)], b_ub=np.zeros(m),
                   A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                   bounds=[(0, None)] * n + [(None, None)], method="highs")
    q = np.clip(res2.x[:n], 0, None)
    return p / p.sum(), q / q.sum()


def label_game(A, B, zero_sum=False, max_eq=8):
    """Ensemble d'équilibres distincts (Lemke-Howson depuis toutes les étiquettes)."""
    if zero_sum:
        return [solve_zero_sum(A)]
    m, n = A.shape
    eqs = []
    for k in range(m + n):
        try:
            p, q = lemke_howson(A, B, k)
        except Exception:
            continue
        if nash_error(A, B, p, q) > 1e-6:
            continue
        if not any(np.abs(p - p2).max() < 1e-6 and np.abs(q - q2).max() < 1e-6 for p2, q2 in eqs):
            eqs.append((p, q))
        if len(eqs) >= max_eq:
            break
    return eqs


def _make_one(args):
    seed, m, n, family = args
    rng = np.random.default_rng(seed)
    for _ in range(10):
        A, B = sample_game(m, n, family, rng)
        eqs = label_game(A, B, zero_sum=(family == "zerosum"))
        if eqs:
            return A.astype(np.float32), B.astype(np.float32), eqs, family
    return None


def make_dataset(n_games, sizes, seed=0, families=FAMILIES, weights=None, workers=None):
    """Liste de jeux étiquetés [(A, B, [(p, q), ...], famille), ...]."""
    rng = np.random.default_rng(seed)
    weights = np.ones(len(families)) / len(families) if weights is None else np.asarray(weights)
    tasks = []
    for i in range(n_games):
        m, n = sizes[rng.integers(len(sizes))]
        fam = families[rng.choice(len(families), p=weights)]
        tasks.append((int(rng.integers(2 ** 31)), m, n, fam))
    workers = workers or min(8, os.cpu_count() or 1)
    with Pool(workers) as pool:
        data = [d for d in pool.map(_make_one, tasks, chunksize=64) if d is not None]
    return data


def all_sizes(lo, hi, rectangular=True):
    return [(m, n) for m in range(lo, hi + 1) for n in range(lo, hi + 1) if rectangular or m == n]
