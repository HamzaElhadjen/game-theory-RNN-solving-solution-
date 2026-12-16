"""
gamut.py - partie 2.1 : familles de jeux structurés pour tester la GÉNÉRALISATION.

Jusqu'ici, tous les tests portaient sur des jeux à gains aléatoires (les familles
d'entraînement de games.py). Ici, on génère des familles classiques de la
littérature, inspirées de GAMUT (Nudelman, Wortman, Shoham, Leyton-Brown,
« Run the GAMUT », AAMAS 2004), la bibliothèque de référence pour évaluer les
solveurs de jeux. La plupart n'ont JAMAIS été vues à l'entraînement.

Chaque générateur renvoie (A, B) de taille m x n exactement (toute taille >= 2).

Famille            vue à l'entraînement ?  structure
-----------------  ----------------------  ---------------------------------------
uniforme           oui (référence)         gains i.i.d. U[-1, 1]
somme_nulle        oui                     B = -A
coordination       ~ (covariant rho = 1)   intérêts communs : B = A
quasi_conflit      ~ (covariant rho < 0)   corrélation A/B = -0.9 (presque somme nulle)
blotto             non                     Colonel Blotto : répartition de troupes sur 3 champs
congestion         non                     chaque joueur choisit un sous-ensemble de ressources,
                                           coût = somme des coûts des ressources selon la charge
cyclique           non                     domination cyclique (type Shapley / pierre-feuille-ciseaux
                                           généralisé) : aucun équilibre pur en général
support_complet    non                     somme nulle, équilibre UNIQUE où toutes les actions sont
                                           jouées (le pire cas pour l'énumération des supports)
effort_minimum     non                     jeu d'effort minimum (Van Huyck et al.) : coordination,
                                           nombreux équilibres purs, gains dégénérés (égalités)
dilemme_voyageur   non                     dilemme du voyageur (Basu 1994) : un seul équilibre pur
hotelling          non                     localisation sur une ligne (Hotelling) : somme constante
dominance          oui                     stratégies dominantes (équilibre pur)

Les jeux « économiques » (congestion, effort minimum, voyageur, Hotelling) ont des
gains entiers avec beaucoup d'égalités : ils sont DÉGÉNÉRÉS, ce qui piège certains
algorithmes (Lemke-Howson suppose un jeu non dégénéré). C'est voulu : un jury
demandera si la méthode tient sur de « vrais » jeux, pas seulement sur du bruit.
"""
from __future__ import annotations

import numpy as np

from games import sample_game

# nom -> vue à l'entraînement (oui / partiellement / non)
FAMILLES = {
    "uniforme": "oui", "somme_nulle": "oui", "coordination": "partiel", "quasi_conflit": "partiel",
    "blotto": "non", "congestion": "non", "cyclique": "non", "support_complet": "non",
    "effort_minimum": "non", "dilemme_voyageur": "non", "hotelling": "non", "dominance": "oui",
}


def _blotto(m, n, rng, champs=3):
    """Colonel Blotto : chaque stratégie = répartition de N troupes sur `champs` champs.
    On tire m (resp. n) répartitions distinctes ; gain = nb de champs gagnés - nb perdus."""
    N = 3
    while _ncomp(N, champs) < max(m, n):
        N += 1

    def tirer(k):
        S = set()
        while len(S) < k:
            c = np.sort(rng.choice(N + champs - 1, champs - 1, replace=False))
            x = np.diff(np.r_[-1, c, N + champs - 1]) - 1     # « étoiles et barres »
            S.add(tuple(int(v) for v in x))
        return np.array(sorted(S))

    X, Y = tirer(m), tirer(n)
    A = np.sign(X[:, None, :] - Y[None, :, :]).sum(-1).astype(float)
    return A, -A


def _ncomp(N, k):
    from math import comb
    return comb(N + k - 1, k - 1)


def _congestion(m, n, rng, R=None):
    """Jeu de congestion à 2 joueurs : R ressources de coûts c_r(1) < c_r(2) ;
    stratégie = sous-ensemble non vide de ressources ; gain = - somme des coûts."""
    R = R or max(3, int(np.ceil(np.log2(max(m, n) + 1))) + 1)
    c1 = rng.integers(1, 5, R)
    c2 = c1 + rng.integers(1, 6, R)

    def tirer(k):
        S = set()
        while len(S) < k:
            s = rng.random(R) < 0.5
            if s.any():
                S.add(tuple(s.astype(int)))
        return np.array(sorted(S))

    X, Y = tirer(m), tirer(n)
    load = X[:, None, :] + Y[None, :, :]                             # charge de chaque ressource
    cout = np.where(load == 2, c2, c1)                                 # (m, n, R)
    A = -(X[:, None, :] * cout).sum(-1).astype(float)
    B = -(Y[None, :, :] * cout).sum(-1).astype(float)
    return A, B


def _cyclique(m, n, rng):
    """Domination cyclique : la meilleure réponse à la colonne j est la ligne s(j), et la
    meilleure réponse à la ligne i est une colonne qui « bat » i : cycle sans équilibre pur."""
    A = 0.2 * rng.uniform(-1, 1, (m, n))
    B = 0.2 * rng.uniform(-1, 1, (m, n))
    pr, pc = rng.permutation(m), rng.permutation(n)
    for j in range(n):
        A[pr[j % m], pc[j]] += 1.0                                     # ligne gagnante contre la colonne j
    for i in range(m):
        B[pr[i], pc[(i + 1) % n]] += 1.0                               # colonne gagnante contre la ligne i
    return A, B


def _support_complet(m, n, rng):
    """Équilibre UNIQUE et entièrement mixte (toutes les actions jouées) : jeu à somme nulle
    « doublement centré » autour de (p*, q*) intérieurs, A q* = 0 et p*^T A = 0. Génériquement
    rang(A) = min(m, n) - 1, donc (p*, q*) est l'unique équilibre (jeux carrés). C'est le pire cas
    pour l'énumération des supports (le bon support est le plus grand) et un cas difficile pour
    les réseaux (aucune action à exclure)."""
    p = rng.dirichlet(np.ones(m) * 2)
    q = rng.dirichlet(np.ones(n) * 2)
    A0 = rng.uniform(-1, 1, (m, n))
    A = A0 - (A0 @ q)[:, None] - (p @ A0)[None, :] + p @ A0 @ q
    return A, -A


def _effort_minimum(m, n, rng):
    """Effort minimum : gain = a * min(e1, e2) - c * e_i (a > c > 0). Coordination dégénérée."""
    a, c = rng.uniform(1.5, 3.0), rng.uniform(0.2, 1.0)
    e1, e2 = np.arange(1, m + 1)[:, None], np.arange(1, n + 1)[None, :]
    mn = np.minimum(e1, e2)
    return (a * mn - c * e1).astype(float), (a * mn - c * e2).astype(float)


def _voyageur(m, n, rng):
    """Dilemme du voyageur : chacun annonce un montant ; le plus bas est payé, avec un bonus R
    pour le plus bas et une pénalité R pour le plus haut. Unique équilibre : annonce minimale."""
    R = int(rng.integers(2, 5))
    x, y = np.arange(m)[:, None] + 2.0, np.arange(n)[None, :] + 2.0
    A = np.where(x < y, x + R, np.where(x > y, y - R, x))
    B = np.where(y < x, y + R, np.where(y > x, x - R, y))
    return A.astype(float), B.astype(float)


def _hotelling(m, n, rng):
    """Deux vendeurs choisissent une position sur une rue ; les clients (densité aléatoire)
    vont au plus proche. Gain = part de marché (somme constante = 1)."""
    L = max(m, n)
    w = rng.dirichlet(np.ones(L) * 2)                                  # répartition des clients
    pos = np.arange(L)
    xs = np.sort(rng.choice(L, m, replace=False))
    ys = np.sort(rng.choice(L, n, replace=False))
    A = np.zeros((m, n))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            dx, dy = np.abs(pos - x), np.abs(pos - y)
            A[i, j] = w[dx < dy].sum() + 0.5 * w[dx == dy].sum()
    return A, 1.0 - A


def generer(famille, m, n, rng):
    if famille == "uniforme":
        return sample_game(m, n, "uniform", rng)
    if famille == "somme_nulle":
        return sample_game(m, n, "zerosum", rng)
    if famille == "dominance":
        return sample_game(m, n, "dominance", rng)
    if famille == "coordination":
        A = rng.uniform(-1, 1, (m, n))
        return A, A.copy()
    if famille == "quasi_conflit":
        X, Y = rng.normal(size=(m, n)), rng.normal(size=(m, n))
        return X, -0.9 * X + np.sqrt(1 - 0.81) * Y
    f = {"blotto": _blotto, "congestion": _congestion, "cyclique": _cyclique,
         "support_complet": _support_complet, "effort_minimum": _effort_minimum,
         "dilemme_voyageur": _voyageur, "hotelling": _hotelling}[famille]
    return f(m, n, rng)


def jeux(famille, n_jeux, m, n=None, seed=0):
    """Liste de n_jeux jeux (A, B) float64 de la famille, de taille m x n."""
    n = n or m
    rng = np.random.default_rng([seed, m, n, sorted(FAMILLES).index(famille)])
    return [tuple(x.astype(np.float64) for x in generer(famille, m, n, rng)) for _ in range(n_jeux)]


if __name__ == "__main__":
    from nash_solver import nash_error, solve
    for f in FAMILLES:
        for s in (2, 5, 12):
            A, B = jeux(f, 1, s)[0]
            p, q = solve(A, B)
            assert A.shape == (s, s), (f, A.shape)
            print(f"{f:18s} {s:3d}x{s:<3d} erreur hybride = {nash_error(A, B, p, q):.1e}  "
                  f"support = {(p > 1e-9).sum()}/{(q > 1e-9).sum()}")
