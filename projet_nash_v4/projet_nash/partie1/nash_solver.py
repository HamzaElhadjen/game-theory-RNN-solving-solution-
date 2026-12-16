"""
nash_solver.py - Partie I : équilibre de Nash en stratégies mixtes par optimisation.

Jeu bimatriciel (A, B) de taille m x n :
    - le joueur 1 (lignes) joue p dans le simplexe Delta_m, gain p^T A q
    - le joueur 2 (colonnes) joue q dans le simplexe Delta_n, gain p^T B q

Condition d'indifférence au support (S1 = supp(p), S2 = supp(q)) :
    (A q)_i   = u   pour tout i dans S1,   (A q)_i   <= u  sinon
    (B^T p)_j = v   pour tout j dans S2,   (B^T p)_j <= v  sinon
    sum(p) = 1, sum(q) = 1, p >= 0, q >= 0, p = 0 hors S1, q = 0 hors S2

Deux méthodes, toutes deux par optimisation :

1. ``support_enumeration`` (exacte, petits jeux) : pour chaque couple de
   supports, on résout le système d'indifférence au sens des moindres carrés
   bornés  min ||M x - b||^2  s.c. probabilités >= 0  (problème convexe,
   minimum global atteint ; résidu nul <=> indifférence satisfaite), puis on
   vérifie qu'aucune stratégie hors support n'est une déviation profitable.

2. ``regret_minimization`` (toute taille) : on minimise la fonction
       f(p, q) = sum_i max(0, (Aq)_i - p^T A q)^2 + sum_j max(0, (B^T p)_j - p^T B q)^2
   sur Delta_m x Delta_n (paramétrage softmax, L-BFGS-B, gradient analytique,
   multi-départs). f >= 0 et f = 0 <=> (p, q) est un équilibre de Nash
   <=> indifférence sur le support + pas de déviation profitable.
   La solution est ensuite « polie » : on lit le support et on résout
   exactement le système d'indifférence sur ce support (méthode 1).

API principale :
    p, q = solve(A, B)                 # un équilibre
    eqs  = support_enumeration(A, B)   # tous les équilibres (jeu non dégénéré)
    nash_error(A, B, p, q)             # regret maximal (0 à l'équilibre)
"""
from __future__ import annotations

import time
from itertools import combinations
from math import comb

import numpy as np
from scipy.optimize import lsq_linear, minimize

__all__ = [
    "solve",
    "solve_support",
    "support_enumeration",
    "regret_minimization",
    "nash_error",
    "regrets",
    "random_game",
    "eliminate_dominated",
    "lemke_howson",
    "pns",
    "milp_nash",
    "hybrid",
    "qre_homotopy",
    "pure_equilibria",
]

TOL = 1e-8


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #
def _as_game(A, B=None):
    A = np.asarray(A, dtype=float)
    B = -A if B is None else np.asarray(B, dtype=float)  # B absent : jeu à somme nulle
    if A.ndim != 2 or A.shape != B.shape:
        raise ValueError(f"A et B doivent être des matrices de même taille, reçu {A.shape} et {B.shape}")
    return A, B


def regrets(A, B, p, q):
    """Gain maximal qu'obtient chaque joueur en déviant vers une stratégie pure."""
    A, B = _as_game(A, B)
    p, q = np.asarray(p, float), np.asarray(q, float)
    r1 = np.max(A @ q) - p @ A @ q
    r2 = np.max(B.T @ p) - p @ B @ q
    return float(r1), float(r2)


def nash_error(A, B, p, q):
    """Regret maximal max(r1, r2) ; vaut 0 exactement à un équilibre de Nash."""
    return max(regrets(A, B, p, q))


def random_game(m, n, rng=None, low=-1.0, high=1.0, zero_sum=False):
    """Jeu aléatoire à gains uniformes dans [low, high]."""
    rng = np.random.default_rng(rng)
    A = rng.uniform(low, high, size=(m, n))
    B = -A if zero_sum else rng.uniform(low, high, size=(m, n))
    return A, B


def _scale(A, B):
    """Normalise les gains (n'altère pas les équilibres) pour des tolérances homogènes."""
    s = max(np.ptp(A), np.ptp(B))
    s = s if s > 1e-12 else 1.0      # jeu constant (ex. réduit à 1 x 1)
    return A / s, B / s, s


def eliminate_dominated(A, B):
    """
    Élimination itérée des stratégies pures strictement dominées (par une
    stratégie pure). Ne supprime aucun équilibre de Nash. Renvoie les indices
    (lignes, colonnes) conservés.
    """
    A, B = _as_game(A, B)
    R, C = list(range(A.shape[0])), list(range(A.shape[1]))
    changed = True
    while changed:
        changed = False
        sub = A[np.ix_(R, C)]
        keep = [i for i in range(len(R))
                if not np.any(np.all(sub > sub[i], axis=1))]
        if len(keep) < len(R):
            R, changed = [R[i] for i in keep], True
        sub = B[np.ix_(R, C)]
        keep = [j for j in range(len(C))
                if not np.any(np.all(sub > sub[:, [j]], axis=0))]
        if len(keep) < len(C):
            C, changed = [C[j] for j in keep], True
    return R, C


def _embed(x, idx, size):
    out = np.zeros(size)
    out[idx] = x
    return out


# --------------------------------------------------------------------------- #
# Méthode 1 : système d'indifférence sur un support donné
# --------------------------------------------------------------------------- #
def _indifference_lsq(M, S_own, S_other):
    """
    Résout pour la stratégie y (support S_other) de l'ADVERSAIRE la condition
    d'indifférence du joueur dont la matrice de gains est M (lignes = ses actions) :
        (M y)_i - w = 0   pour i dans S_own
        sum(y)      = 1
    par moindres carrés bornés : variables (y_S_other >= 0, w libre).
    Renvoie (y complet, w, résidu).
    """
    k, l = len(S_own), len(S_other)
    Msub = M[np.ix_(S_own, S_other)]
    # Matrice du système linéaire  [Msub  -1] [y; w] = [0]
    #                               [1..1   0]          [1]
    lhs = np.zeros((k + 1, l + 1))
    lhs[:k, :l] = Msub
    lhs[:k, l] = -1.0
    lhs[k, :l] = 1.0
    rhs = np.zeros(k + 1)
    rhs[k] = 1.0

    # Cas carré non dégénéré : solution directe (minimum du problème des moindres carrés)
    if k == l:
        try:
            x = np.linalg.solve(lhs, rhs)
            if np.all(x[:l] >= -TOL):
                y = np.zeros(M.shape[1])
                y[list(S_other)] = np.clip(x[:l], 0, None)
                y /= y.sum()
                return y, x[l], float(np.linalg.norm(lhs @ x - rhs))
            # sinon : pas de solution >= 0 sur ce support (si le système est régulier)
            return None, None, np.inf
        except np.linalg.LinAlgError:
            pass  # système singulier -> moindres carrés bornés

    lb = np.r_[np.zeros(l), -np.inf]
    ub = np.r_[np.full(l, np.inf), np.inf]
    res = lsq_linear(lhs, rhs, bounds=(lb, ub), method="bvls", tol=1e-12)
    y = np.zeros(M.shape[1])
    y[list(S_other)] = np.clip(res.x[:l], 0, None)
    if y.sum() <= 0:
        return None, None, np.inf
    y /= y.sum()
    return y, res.x[l], float(np.linalg.norm(res.fun))


def solve_support(A, B, S1, S2, tol=1e-7):
    """
    Cherche un équilibre de supports S1 (joueur 1) et S2 (joueur 2).
    q est déterminé par l'indifférence du joueur 1 (matrice A),
    p par l'indifférence du joueur 2 (matrice B^T).
    Renvoie (p, q) si c'est un équilibre, sinon None.
    """
    A, B = _as_game(A, B)
    S1, S2 = list(S1), list(S2)
    q, u, res_q = _indifference_lsq(A, S1, S2)
    if q is None or res_q > tol:
        return None
    p, v, res_p = _indifference_lsq(B.T, S2, S1)
    if p is None or res_p > tol:
        return None
    # Conditions hors support : aucune déviation profitable
    if nash_error(A, B, p, q) > tol:
        return None
    return p, q


def _support_pairs(m, n, equal_sizes=True):
    for k in range(1, min(m, n) + 1) if equal_sizes else range(1, m + 1):
        sizes2 = [k] if equal_sizes else range(1, n + 1)
        for S1 in combinations(range(m), k):
            for l in sizes2:
                for S2 in combinations(range(n), l):
                    yield S1, S2


def n_support_pairs(m, n, equal_sizes=True):
    if equal_sizes:
        return comb(m + n, m) - 1
    return (2 ** m - 1) * (2 ** n - 1)


def support_enumeration(A, B=None, first_only=False, equal_sizes=True, tol=1e-7, reduce=True,
                        time_limit=None):
    """
    Énumère les couples de supports (par taille croissante) et renvoie la liste
    des équilibres trouvés [(p, q), ...]. Pour un jeu non dégénéré, les supports
    d'un équilibre ont la même taille (equal_sizes=True suffit) ;
    equal_sizes=False traite aussi les jeux dégénérés (plus coûteux).
    reduce=True élimine d'abord les stratégies strictement dominées (aucun
    équilibre n'est perdu).
    """
    A0, B0 = _as_game(A, B)
    M0, N0 = A0.shape
    R, C = eliminate_dominated(A0, B0) if reduce else (list(range(M0)), list(range(N0)))
    A, B, _ = _scale(A0[np.ix_(R, C)], B0[np.ix_(R, C)])
    m, n = A.shape
    found = []
    t0 = time.perf_counter()
    for S1, S2 in _support_pairs(m, n, equal_sizes):
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            break
        sol = solve_support(A, B, S1, S2, tol)
        if sol is None:
            continue
        p, q = sol
        if any(np.allclose(p, p2, atol=1e-6) and np.allclose(q, q2, atol=1e-6) for p2, q2 in found):
            continue
        found.append((p, q))
        if first_only:
            break
    return [(_embed(p, R, M0), _embed(q, C, N0)) for p, q in found]


# --------------------------------------------------------------------------- #
# Méthode 2 : minimisation de la fonction de regret (toute taille)
# --------------------------------------------------------------------------- #
def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def _objective(z, A, B, m):
    """f(p, q) et son gradient par rapport aux paramètres softmax z = (a, b)."""
    p, q = _softmax(z[:m]), _softmax(z[m:])
    Aq, BTp = A @ q, B.T @ p
    r = Aq - p @ Aq          # avantage de chaque ligne pure sur p
    s = BTp - BTp @ q        # avantage de chaque colonne pure sur q
    g, h = np.maximum(r, 0), np.maximum(s, 0)
    f = g @ g + h @ h
    # Gradient par rapport à p et q
    gp = -2 * g.sum() * Aq + 2 * (B @ h - h.sum() * (B @ q))
    gq = 2 * (A.T @ g - g.sum() * (A.T @ p)) - 2 * h.sum() * BTp
    # Règle de la chaîne à travers softmax : dz = x * (gx - <x, gx>)
    ga = p * (gp - p @ gp)
    gb = q * (gq - q @ gq)
    return f, np.r_[ga, gb]


def _polish(A, B, p, q, tol):
    """Identifie le support et résout exactement le système d'indifférence."""
    Aq, BTp = A @ q, B.T @ p
    cands = []
    for thr in (1e-2, 1e-3, 1e-4):
        cands.append((np.flatnonzero(p > thr), np.flatnonzero(q > thr)))
    # support = ensemble des meilleures réponses (presque) atteintes
    for eps in (1e-3, 1e-2):
        cands.append((np.flatnonzero(Aq >= Aq.max() - eps), np.flatnonzero(BTp >= BTp.max() - eps)))
    for S1, S2 in cands:
        if len(S1) == 0 or len(S2) == 0:
            continue
        sol = solve_support(A, B, S1, S2, tol)
        if sol is not None:
            return sol
    return None


def regret_minimization(A, B=None, n_starts=20, rng=0, tol=1e-7, maxiter=2000, polish=True,
                        reduce=True, return_info=False):
    """
    Minimise f(p, q) (voir en-tête) depuis plusieurs points de départ.
    reduce=True : élimine d'abord les stratégies strictement dominées.
    Renvoie (p, q) ; avec return_info=True renvoie aussi un dict de diagnostic.
    """
    A0, B0 = _as_game(A, B)
    M0, N0 = A0.shape
    R, C = eliminate_dominated(A0, B0) if reduce else (list(range(M0)), list(range(N0)))
    A, B, _ = _scale(A0[np.ix_(R, C)], B0[np.ix_(R, C)])
    m, n = A.shape
    rng = np.random.default_rng(rng)
    best = (np.inf, None, None)
    info = {"starts": 0, "polished": False, "reduced_shape": (m, n)}
    for k in range(n_starts):
        # départ au centre du simplexe, puis départs aléatoires (logits gaussiens)
        z0 = np.zeros(m + n) if k == 0 else rng.normal(scale=2.0, size=m + n)
        res = minimize(_objective, z0, args=(A, B, m), jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter, "ftol": 1e-15, "gtol": 1e-12})
        p, q = _softmax(res.x[:m]), _softmax(res.x[m:])
        info["starts"] = k + 1
        if polish:
            sol = _polish(A, B, p, q, tol)
            if sol is not None:
                info["polished"] = True
                p, q = sol
        err = nash_error(A, B, p, q)
        if err < best[0]:
            best = (err, p, q)
        if err <= tol:
            break
    info["error"] = best[0]
    p, q = _embed(best[1], R, M0), _embed(best[2], C, N0)
    return (p, q, info) if return_info else (p, q)


# --------------------------------------------------------------------------- #
# Méthodes de l'état de l'art (références pour le benchmark)
# --------------------------------------------------------------------------- #
def lemke_howson(A, B=None, k0=0, max_pivots=100000):
    """
    Algorithme de Lemke-Howson (1964) : pivotage complémentaire sur les polytopes
    de meilleure réponse. Termine toujours (jeu non dégénéré) ; k0 = étiquette
    initialement abandonnée (0..m+n-1).
    """
    A0, B0 = _as_game(A, B)
    m, n = A0.shape
    A = A0 - A0.min() + 1.0          # gains strictement positifs (équilibres inchangés)
    B = B0 - B0.min() + 1.0
    # Colonnes = étiquettes 0..m+n-1, dernière colonne = second membre.
    # T_Q : A y + r = 1  (étiquettes i<m : écarts r_i ; m+j : variables y_j)
    TQ = np.hstack([np.eye(m), A, np.ones((m, 1))])
    # T_P : B^T x + s = 1 (étiquettes i<m : variables x_i ; m+j : écarts s_j)
    TP = np.hstack([B.T, np.eye(n), np.ones((n, 1))])
    basis = {"Q": list(range(m)), "P": list(range(m, m + n))}
    tabs = {"Q": TQ, "P": TP}

    def pivot(name, col):
        T, bas = tabs[name], basis[name]
        c = T[:, col]
        pos = c > 1e-12
        if not pos.any():
            raise RuntimeError("Lemke-Howson : rayon non borné (jeu dégénéré ?)")
        ratios = np.full(len(c), np.inf)
        ratios[pos] = T[pos, -1] / c[pos]
        r = int(np.argmin(ratios))
        T[r] /= T[r, col]
        for i in range(T.shape[0]):
            if i != r:
                T[i] -= T[i, col] * T[r]
        leaving = bas[r]
        bas[r] = col
        return leaving

    entering = k0
    name = "P" if k0 < m else "Q"
    for _ in range(max_pivots):
        leaving = pivot(name, entering)
        if leaving == k0:
            break
        entering = leaving
        name = "Q" if name == "P" else "P"
    x, y = np.zeros(m), np.zeros(n)
    for r, lab in enumerate(basis["P"]):
        if lab < m:
            x[lab] = tabs["P"][r, -1]
    for r, lab in enumerate(basis["Q"]):
        if lab >= m:
            y[lab - m] = tabs["Q"][r, -1]
    return x / x.sum(), y / y.sum()


def _undominated_given(M, S):
    """Colonnes de M non conditionnellement dominées étant donné les lignes S."""
    sub = M[list(S)]                                   # k x n
    dom = np.all(sub[:, :, None] > sub[:, None, :], axis=0)   # dom[j', j] : j' domine j
    return list(np.flatnonzero(~dom.any(axis=0)))


def pns(A, B=None, tol=1e-7, max_size=None, restrict=None, time_limit=None):
    """
    Porter, Nudelman & Shoham (2004) : énumération des supports par taille
    croissante (petits supports d'abord), avec élagage par dominance
    conditionnelle. Cas non dégénéré : |S1| = |S2|.
    restrict=(R, C) limite la recherche à un sous-ensemble de stratégies
    (utilisé par la méthode hybride) ; l'équilibre est vérifié sur le jeu complet.
    """
    A, B = _as_game(A, B)
    A, B, _ = _scale(A, B)
    m, n = A.shape
    R, C = restrict if restrict is not None else (list(range(m)), list(range(n)))
    R, C = list(R), list(C)
    Ar, Br = A[np.ix_(R, C)], B[np.ix_(R, C)]
    K = min(len(R), len(C)) if max_size is None else min(max_size, len(R), len(C))
    t0 = time.perf_counter()
    for k in range(1, K + 1):
        for S1 in combinations(range(len(R)), k):
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                return None
            cols = _undominated_given(Br, S1)            # colonnes utiles face à S1
            if len(cols) < k:
                continue
            for S2 in combinations(cols, k):
                rows = _undominated_given(Ar.T, S2)      # lignes utiles face à S2
                if not set(S1) <= set(rows):
                    continue
                sol = solve_support(A, B, [R[i] for i in S1], [C[j] for j in S2], tol)
                if sol is not None:
                    return sol
    return None


def milp_nash(A, B=None, time_limit=60.0):
    """
    Formulation MILP de Sandholm, Gilpin & Conitzer (2005) : les variables
    binaires s_i, w_j choisissent le support ; l'indifférence est imposée par
    r_i = u - (Aq)_i, r_i <= s_i, p_i <= 1 - s_i (idem joueur 2). Résolu par HiGHS.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    A0, B0 = _as_game(A, B)
    A = (A0 - A0.min()) / max(np.ptp(A0), 1e-12)   # gains dans [0, 1] -> regrets <= 1
    B = (B0 - B0.min()) / max(np.ptp(B0), 1e-12)
    m, n = A.shape
    ip, iq, iu, iv = 0, m, m + n, m + n + 1
    ir, it, is_, iw = m + n + 2, 2 * m + n + 2, 2 * m + 2 * n + 2, 3 * m + 2 * n + 2
    N = 3 * m + 3 * n + 2
    M = lil_matrix((3 * m + 3 * n + 2, N))
    lb, ub, k = [], [], 0
    for i in range(m):    # u - (Aq)_i - r_i = 0
        M[k, iu] = 1; M[k, iq:iq + n] = -A[i]; M[k, ir + i] = -1; lb.append(0); ub.append(0); k += 1
    for j in range(n):    # v - (B^T p)_j - t_j = 0
        M[k, iv] = 1; M[k, ip:ip + m] = -B[:, j]; M[k, it + j] = -1; lb.append(0); ub.append(0); k += 1
    for i in range(m):    # p_i + s_i <= 1  et  r_i - s_i <= 0
        M[k, ip + i] = 1; M[k, is_ + i] = 1; lb.append(-np.inf); ub.append(1); k += 1
        M[k, ir + i] = 1; M[k, is_ + i] = -1; lb.append(-np.inf); ub.append(0); k += 1
    for j in range(n):
        M[k, iq + j] = 1; M[k, iw + j] = 1; lb.append(-np.inf); ub.append(1); k += 1
        M[k, it + j] = 1; M[k, iw + j] = -1; lb.append(-np.inf); ub.append(0); k += 1
    M[k, ip:ip + m] = 1; lb.append(1); ub.append(1); k += 1
    M[k, iq:iq + n] = 1; lb.append(1); ub.append(1); k += 1
    blb, bub = np.zeros(N), np.ones(N)
    blb[[iu, iv]], bub[[iu, iv]] = 0, 1
    integ = np.zeros(N)
    integ[is_:] = 1
    res = milp(np.zeros(N), constraints=LinearConstraint(M.tocsr(), lb, ub),
               bounds=Bounds(blb, bub), integrality=integ, options={"time_limit": time_limit})
    if res.x is None:
        raise RuntimeError("MILP : pas de solution dans le temps imparti")
    p, q = np.clip(res.x[:m], 0, None), np.clip(res.x[m:m + n], 0, None)
    p, q = p / p.sum(), q / q.sum()
    sol = solve_support(A0, B0, np.flatnonzero(p > 1e-6), np.flatnonzero(q > 1e-6))
    return sol if sol is not None else (p, q)


# --------------------------------------------------------------------------- #
# Contribution 1 : homotopie logit-QRE (suivi de chemin) + polissage
# --------------------------------------------------------------------------- #
def qre_homotopy(A, B=None, tol=1e-7, lam_max=1e8, max_steps=5000, h0=0.3, close=0.02,
                 return_info=False, orientation=None, time_limit=None):
    """
    Suit, par continuation pseudo-longueur d'arc (prédicteur tangent +
    correcteur de Newton), la branche principale des équilibres à réponse
    quantale logit (McKelvey & Palfrey 1995 ; Turocy 2005) :

        p = softmax(lam * A q),   q = softmax(lam * B^T p),   lam : 0 -> +inf

    écrit en logits (a, b) avec a_0 = b_0 = 0 :
        H(a, b, lam) = [ a_i - lam((Aq)_i - (Aq)_0) ,  b_j - lam((B^T p)_j - (B^T p)_0) ] = 0.
    En lam = 0 la solution est unique (p, q uniformes) ; quand lam -> inf la
    branche converge vers un équilibre de Nash (« équilibre logit limite »).
    Dès que lam > 2, on lit le support courant et on résout le système
    d'indifférence (polissage) : on s'arrête dès qu'il est certifié.

    Intérêt : (i) aucun minimum local (on suit un chemin, on ne descend pas
    une fonction non convexe) ; (ii) sélection d'UN équilibre canonique,
    déterministe, qui varie continûment avec les gains -> cibles cohérentes
    pour l'apprentissage de la Partie II.
    """
    if orientation is None:                       # 2 essais : tangente, puis déterminant
        kw = dict(tol=tol, lam_max=lam_max, max_steps=max_steps, h0=h0, close=close, time_limit=time_limit)
        p, q, info = qre_homotopy(A, B, orientation="tangent", return_info=True, **kw)
        if not info["certified"]:
            p2, q2, info2 = qre_homotopy(A, B, orientation="det", return_info=True, **kw)
            if info2["certified"]:
                p, q, info = p2, q2, info2
        return (p, q, info) if return_info else (p, q)
    A0, B0 = _as_game(A, B)
    A, B, _ = _scale(A0, B0)
    m, n = A.shape
    N = m + n - 2
    info = {"steps": 0, "lam": 0.0, "certified": False, "orientation": orientation}
    state = {}
    if m == 1 or n == 1:                          # jeu trivial : meilleure réponse
        p = _embed([1.0], [int(np.argmax(A[:, 0]))], m) if n == 1 else np.ones(1)
        q = _embed([1.0], [int(np.argmax(B[0]))], n) if m == 1 else np.ones(1)
        info["certified"] = True
        return (p, q, info) if return_info else (p, q)

    def unpack(x):
        a, b = np.r_[0.0, x[:m - 1]], np.r_[0.0, x[m - 1:N]]
        return _softmax(a), _softmax(b), a, b

    def H(x):
        lam = x[N]
        p, q, a, b = unpack(x)
        u, v = A @ q, B.T @ p
        return np.r_[a[1:] - lam * (u[1:] - u[0]), b[1:] - lam * (v[1:] - v[0])]

    def DH(x):
        lam = x[N]
        p, q, a, b = unpack(x)
        u, v = A @ q, B.T @ p
        Jq, Jp = np.diag(q) - np.outer(q, q), np.diag(p) - np.outer(p, p)   # jacobiennes softmax
        D1 = (A[1:] - A[0]) @ Jq[:, 1:]
        D2 = (B.T[1:] - B.T[0]) @ Jp[:, 1:]
        Jz = np.block([[np.eye(m - 1), -lam * D1], [-lam * D2, np.eye(n - 1)]])
        Jl = -np.r_[u[1:] - u[0], v[1:] - v[0]]
        return np.hstack([Jz, Jl[:, None]])

    def tangent(D, prev=None):
        # vecteur unitaire du noyau de D (N x N+1), orienté dans le sens de
        # parcours précédent (continuité de la tangente : on franchit ainsi les
        # points de rebroussement où lam décroît temporairement).
        # Variante orientation="det" : le signe de det([D ; t]) est conservé le
        # long du chemin (Allgower & Georg) ; plus robuste aux grands pas, mais
        # bloque aux bifurcations des jeux symétriques -> utilisée en 2e essai.
        Qm, _ = np.linalg.qr(D.T, mode="complete")
        t = Qm[:, -1]
        if prev is None:
            t = t if t[N] > 0 else -t                   # on part vers lam croissant
            state["sign"] = np.sign(np.linalg.slogdet(np.vstack([D, t]))[0])
            return t
        if orientation == "det":
            return t if np.sign(np.linalg.slogdet(np.vstack([D, t]))[0]) == state["sign"] else -t
        return t if t @ prev >= 0 else -t

    x = np.zeros(N + 1)
    t = tangent(DH(x))
    h = h0
    t_debut = time.perf_counter()
    with np.errstate(all="ignore"):
        while info["steps"] < max_steps:
            if time_limit is not None and time.perf_counter() - t_debut > time_limit:
                break                                   # limite de temps (banc d'essai de la Partie IV)
            info["steps"] += 1
            xp, ok = x + h * t, False
            for _ in range(6):                          # correcteur de Newton
                r, D = H(xp), DH(xp)
                if not (np.all(np.isfinite(r)) and np.all(np.isfinite(D))):
                    break
                try:
                    dx = np.linalg.solve(np.vstack([D, t]), -np.r_[r, 0.0])
                except np.linalg.LinAlgError:
                    break
                if not np.all(np.isfinite(dx)):
                    break
                xp = xp + dx
                if np.linalg.norm(dx) < 1e-9 * (1 + np.linalg.norm(xp)):
                    ok = True
                    break
            if ok:
                tn = tangent(DH(xp), t)
                p0, q0, _, _ = unpack(x)
                p1, q1, _, _ = unpack(xp)
                ok = (tn @ t >= 0.9                     # virage modéré
                      and xp[N] > 0                     # on reste sur la branche lam > 0
                      and max(np.abs(p1 - p0).max(), np.abs(q1 - q0).max()) < 0.2)  # pas de saut de branche
            if not ok:
                h /= 2
                if h < 1e-8:
                    break
                continue
            x, t = xp, tn
            h = min(1.5 * h, 0.5 * (1 + np.linalg.norm(x)))
            info["lam"] = float(x[N])
            if x[N] > 2:
                p, q, _, _ = unpack(x)
                sol = _polish(A, B, p, q, tol)
                # on n'accepte que l'équilibre vers lequel converge la branche
                # (sinon on pourrait « sauter » sur un autre équilibre du jeu)
                if sol is not None and max(np.abs(sol[0] - p).max(), np.abs(sol[1] - q).max()) < close:
                    info["certified"] = True
                    return (*sol, info) if return_info else sol
            if x[N] > lam_max:
                break
    p, q, _, _ = unpack(x)
    return (p, q, info) if return_info else (p, q)


# --------------------------------------------------------------------------- #
# Contribution 2 : méthode hybride « portfolio certifié »
# --------------------------------------------------------------------------- #
def pure_equilibria(A, B=None):
    """Tous les équilibres purs, en O(mn) (vectorisé)."""
    A, B = _as_game(A, B)
    mask = (A >= A.max(axis=0, keepdims=True)) & (B >= B.max(axis=1, keepdims=True))
    return [(_embed([1.0], [i], A.shape[0]), _embed([1.0], [j], A.shape[1]))
            for i, j in zip(*np.nonzero(mask))]


def hybrid(A, B=None, tol=1e-7, pns_size=2, n_starts=10, rng=0, return_info=False, pns_time=1.0):
    """
    Méthode hybride proposée (voir rapport). Chaque étape est plus coûteuse
    mais plus générale que la précédente, et tout candidat est « certifié » :
    on lit son support puis on résout exactement le système d'indifférence
    (moindres carrés bornés) et on vérifie le regret maximal.

      0. élimination itérée des stratégies strictement dominées ;
      1. équilibres purs (O(mn)) ;
      2. Lemke-Howson depuis plusieurs étiquettes (rapide, supports
         quelconques, mais peut échouer sur un jeu dégénéré) ;
      3. PNS limité aux petits supports (|S| <= pns_size), robuste aux jeux
         dégénérés grâce aux moindres carrés bornés ;
      4. homotopie logit-QRE + polissage ;
      5. minimisation du regret f(p, q) multi-départs + polissage (marche aussi
         quand Lemke-Howson échoue sur un jeu dégénéré) ;
      6. énumération complète des supports (y compris tailles différentes)
         si le jeu réduit est petit.
    """
    A0, B0 = _as_game(A, B)
    M0, N0 = A0.shape
    R0, C0 = eliminate_dominated(A0, B0)
    A, B, _ = _scale(A0[np.ix_(R0, C0)], B0[np.ix_(R0, C0)])
    m, n = A.shape
    info = {"stage": None, "reduced_shape": (m, n)}

    def done(p, q, stage):
        info["stage"] = stage
        info["error"] = nash_error(A, B, p, q)
        p, q = _embed(p, R0, M0), _embed(q, C0, N0)
        return (p, q, info) if return_info else (p, q)

    def certify(p, q):
        sol = solve_support(A, B, np.flatnonzero(p > 1e-9), np.flatnonzero(q > 1e-9), tol)
        if sol is not None:
            return sol
        return (p, q) if nash_error(A, B, p, q) <= tol else None

    eq = pure_equilibria(A, B)
    if eq:
        return done(*eq[0], "pur")
    for k0 in range(min(m + n, 6)):
        try:
            sol = certify(*lemke_howson(A, B, k0=k0))
        except (RuntimeError, FloatingPointError, ZeroDivisionError):
            sol = None
        if sol is not None:
            return done(*sol, "lemke-howson")
    # limite de temps : sur un grand jeu dégénéré sans équilibre à petit support (ex. Blotto 100x100),
    # les C(n, 2)^2 couples de supports prendraient des heures
    sol = pns(A, B, tol=tol, max_size=pns_size, time_limit=pns_time)
    if sol is not None:
        return done(*sol, "pns")
    p, q, inf_q = qre_homotopy(A, B, tol=tol, return_info=True)
    if inf_q["certified"]:
        return done(p, q, "qre")
    p, q, _ = regret_minimization(A, B, n_starts=n_starts, rng=rng, tol=tol, reduce=False,
                                  return_info=True)
    if nash_error(A, B, p, q) <= tol:
        return done(p, q, "optimisation")
    if n_support_pairs(m, n, equal_sizes=False) <= 2e5:
        eqs = support_enumeration(A, B, first_only=True, equal_sizes=False, tol=tol, reduce=False)
        if eqs:
            return done(*eqs[0], "énumération")
    raise RuntimeError("hybride : aucun équilibre trouvé")


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
METHODS = ("hybrid", "qre", "enumeration", "optimization", "pns", "lemke-howson", "milp")


def solve(A, B=None, method="hybrid", tol=1e-7, **kwargs):
    """
    Calcule UN équilibre de Nash en stratégies mixtes du jeu (A, B).

    A, B   : matrices de gains m x n des joueurs 1 (lignes) et 2 (colonnes).
             B=None -> jeu à somme nulle (B = -A).
    method : "hybrid" (défaut : le plus rapide, certifié),
             "qre" (équilibre canonique « logit limite » : recommandé pour
             générer des cibles d'apprentissage cohérentes, Partie II),
             "enumeration", "optimization", "pns", "lemke-howson" ou "milp".
    tol    : tolérance sur le regret maximal (gains normalisés, amplitude 1).
    Renvoie (p, q) : vecteurs de probabilités de tailles m et n.
    Lève RuntimeError si aucun équilibre n'est trouvé.
    """
    A, B = _as_game(A, B)
    if method == "hybrid":
        p, q = hybrid(A, B, tol=tol, **kwargs)
    elif method == "qre":
        p, q = qre_homotopy(A, B, tol=tol, **kwargs)
    elif method == "enumeration":
        eqs = support_enumeration(A, B, first_only=True, tol=tol) or \
            support_enumeration(A, B, first_only=True, equal_sizes=False, tol=tol)
        if not eqs:
            raise RuntimeError("énumération : aucun équilibre trouvé")
        p, q = eqs[0]
    elif method == "optimization":
        p, q = regret_minimization(A, B, tol=tol, **kwargs)
    elif method == "pns":
        sol = pns(A, B, tol=tol, **kwargs)
        if sol is None:
            raise RuntimeError("PNS : aucun équilibre trouvé (jeu dégénéré ?)")
        p, q = sol
    elif method == "lemke-howson":
        p, q = lemke_howson(A, B, **kwargs)
    elif method == "milp":
        p, q = milp_nash(A, B, **kwargs)
    else:
        raise ValueError(f"méthode inconnue : {method} (choix : {METHODS})")
    s = max(np.ptp(A), np.ptp(B), 1e-12)
    if nash_error(A, B, p, q) / s > tol * 10:
        raise RuntimeError(f"{method} : regret {nash_error(A, B, p, q) / s:.1e} > tolérance")
    return p, q


if __name__ == "__main__":
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    p, q = solve(rps)
    print("Pierre-papier-ciseaux :", np.round(p, 4), np.round(q, 4), "regret", nash_error(rps, -rps, p, q))
