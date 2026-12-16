"""
selecteur.py - partie 2.3 : SÉLECTEUR APPRIS « quelle méthode pour quel jeu ? ».

Problème de la SÉLECTION D'ALGORITHMES (Rice, 1976 ; SATzilla, Xu et al. JAIR 2008 ;
pour les jeux : Leyton-Brown, Nudelman & Shoham, « Empirical hardness models », 2009).
Aucune méthode n'est la meilleure partout : Lemke-Howson est très rapide mais peut
échouer, PNS est imbattable sur les petits supports mais explose sur les grands,
les réseaux coûtent un temps fixe, etc. Le sélecteur regarde des CARACTÉRISTIQUES
bon marché du jeu (calculées en O(mn) à O(m²n)) et prédit, pour chaque méthode,
son coût ; on lance seulement la méthode prédite la moins chère. Le temps de calcul des
caractéristiques et de la prédiction est compté dans le coût du sélecteur.

Garantie d'exactitude (« filet de sécurité ») : si la méthode choisie ne rend pas un
équilibre exact, on lance l'hybride de la partie 1. Le résultat est donc toujours
exact ; seul le TEMPS dépend de la qualité du choix.
    coût(méthode) = temps(méthode)                       si elle rend un équilibre exact
                  = temps(méthode) + temps(hybride)       sinon

Candidates : les méthodes « de base » (Lemke-Howson, PNS, QRE, optimisation, NashFormer-C,
NashNet-C). L'HYBRIDE de la partie 1 n'est pas une candidate : c'est déjà un portefeuille ÉCRIT
À LA MAIN (équilibres purs, puis Lemke-Howson, puis PNS, QRE...). La question devient donc :
un portefeuille APPRIS sur les mêmes briques fait-il aussi bien qu'un portefeuille conçu par un
expert ? L'hybride sert aussi de filet de sécurité.

Références de comparaison (vocabulaire standard du domaine) :
    SBS  « single best solver » : la meilleure méthode UNIQUE (même choix pour tous les jeux),
         choisie sur les jeux d'apprentissage ;
    hybride : le portefeuille écrit à la main de la partie 1 ;
    VBS  « virtual best solver » (oracle) : la meilleure méthode de CHAQUE jeu, connue après coup ;
    fossé comblé = (coût SBS - coût sélecteur) / (coût SBS - coût VBS)   (100 % = oracle).

Validation :
    - croisée à 5 plis (jeux de toutes les familles mélangés) ;
    - « une famille laissée de côté » : on apprend sur 11 familles, on teste sur la 12e,
      JAMAIS vue (test de généralisation le plus dur).

Entrée  : resultats/donnees/familles.json (evaluate_familles.py)
Sorties : resultats/donnees/selecteur.json ; runs/selecteur.pkl (modèle final)
Usage   : python selecteur.py [--modele arbre|foret]

Modèle par défaut : un ARBRE DE DÉCISION (profondeur 8) qui prédit le log du coût de chaque
méthode. Une forêt aléatoire est un peu plus précise mais ~30 fois plus lente à interroger
(quelques ms) : quand les jeux se résolvent eux-mêmes en quelques ms, ce surcoût annule le gain.
Le temps d'une prédiction est mesuré et COMPTÉ dans le coût du sélecteur.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "partie1"))
from chemins import DONNEES as RES, FIGURES  # noqa: E402
EXACT = 1e-6
SECOURS = "hybride"


# --------------------------------------------------------------------------- #
# Caractéristiques d'un jeu (rapides, O(mn) ou O(m²n) vectorisé, invariantes par permutation)
# --------------------------------------------------------------------------- #
FEATS = ["m", "n", "log_mn", "ratio_mn", "corr_AB", "distinctes_A", "distinctes_B", "n_purs", "a_pur",
         "domines_lignes", "domines_colonnes", "br_lignes", "br_colonnes", "ecart_type_A", "ecart_type_B",
         "asym_A", "asym_B"]


def caracteristiques(A, B):
    from nash_solver import pure_equilibria
    A, B = np.asarray(A, float), np.asarray(B, float)
    m, n = A.shape
    An = (A - A.min()) / max(np.ptp(A), 1e-12)
    Bn = (B - B.min()) / max(np.ptp(B), 1e-12)
    a, b = An.ravel(), Bn.ravel()
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else 0.0
    # stratégies strictement dominées par une autre stratégie pure (un seul tour, vectorisé :
    # l'élimination itérée complète de la partie 1 coûterait plus cher que certains solveurs)
    dom_l = (A[None, :, :] > A[:, None, :]).all(-1).any(1).mean()      # ligne i dominée par une ligne k
    dom_c = (B.T[None, :, :] > B.T[:, None, :]).all(-1).any(1).mean()  # colonne j dominée par une colonne k
    purs = len(pure_equilibria(A, B))

    def asym(x):
        s = x.std()
        return float(((x - x.mean()) ** 3).mean() / s ** 3) if s > 1e-12 else 0.0

    x = {"m": m, "n": n, "log_mn": float(np.log(m * n)), "ratio_mn": m / n,
         "corr_AB": corr,                                                  # -1 : somme nulle ; +1 : intérêts communs
         "distinctes_A": len(np.unique(np.round(a, 9))) / (m * n),         # < 1 : gains égaux -> jeu dégénéré
         "distinctes_B": len(np.unique(np.round(b, 9))) / (m * n),
         "n_purs": purs / min(m, n), "a_pur": float(purs > 0),
         "domines_lignes": dom_l, "domines_colonnes": dom_c,
         "br_lignes": len(np.unique(An.argmax(0))) / m,                    # diversité des meilleures réponses
         "br_colonnes": len(np.unique(Bn.argmax(1))) / n,
         "ecart_type_A": float(a.std()), "ecart_type_B": float(b.std()), "asym_A": asym(a), "asym_B": asym(b)}
    return {k: float(x[k]) for k in FEATS}


# --------------------------------------------------------------------------- #
# Coûts
# --------------------------------------------------------------------------- #
def couts(jeux, methodes):
    """Matrices (jeux x méthodes) : coût avec filet de sécurité, exact (sans secours), temps brut."""
    E = np.array([[j["eps"][m] for m in methodes] for j in jeux], float)
    T = np.array([[j["temps_ms"][m] for m in methodes] for j in jeux], float)
    ok = (E < EXACT) & ~np.isnan(E)
    ts = T[:, methodes.index(SECOURS)]
    T0 = np.nan_to_num(T, nan=0.0)                       # méthode non lancée (trop grand) : échec immédiat
    cout = np.where(ok, T0, T0 + ts[:, None])
    return cout, ok, T0


def _modele(kind, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor
    if kind == "arbre":
        return DecisionTreeRegressor(max_depth=8, min_samples_leaf=3, random_state=seed)
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1)


def latence(mdl, X, n=100):
    """Temps moyen (ms) d'UNE prédiction (un jeu à la fois, comme en usage réel)."""
    import time
    idx = np.arange(min(n, len(X)))
    mdl.predict(X[:1])
    t0 = time.perf_counter()
    for i in idx:
        mdl.predict(X[i:i + 1])
    return 1e3 * (time.perf_counter() - t0) / len(idx)


def validation(X, cout, ok, tc, methodes, groupes, kind, mode):
    """Prédictions hors échantillon. mode = 'kfold' ou 'famille'. Renvoie choix[i] et SBS[i] par jeu."""
    from sklearn.model_selection import StratifiedKFold
    N = len(X)
    Y = np.log1p(cout)
    choix, sbs = np.zeros(N, int), np.zeros(N, int)
    if mode == "famille":
        plis = [(np.flatnonzero(groupes != g), np.flatnonzero(groupes == g)) for g in np.unique(groupes)]
    else:
        k = int(min(5, np.bincount(np.unique(groupes, return_inverse=True)[1]).min()))
        k = max(2, k)
        plis = list(StratifiedKFold(k, shuffle=True, random_state=0).split(X, groupes))
    for tr, te in plis:
        mdl = _modele(kind).fit(X[tr], Y[tr])
        choix[te] = mdl.predict(X[te]).argmin(1)
        sbs[te] = cout[tr].mean(0).argmin()             # meilleure méthode unique, choisie sur l'apprentissage
    return choix, sbs


def _fosse(s, sel, v):
    """Part de l'écart SBS -> oracle récupérée ; None si la SBS est déjà quasi optimale (écart < 2 %)."""
    return float((s - sel) / (s - v)) if s - v > 0.02 * s else None


def resume(idx, choix, sbs, cout, ok, tc, T0, methodes, pre=None, hyb=None):
    """pre = (temps_LH, exact_LH, budget_ms) : variante avec PRÉ-SOLVEUR (comme SATzilla) : on lance d'abord
    Lemke-Howson avec un petit budget de temps ; s'il rend un équilibre exact dans le budget, c'est fini (aucune
    caractéristique calculée) ; sinon on paie le budget, puis caractéristiques + méthode choisie."""
    sel = cout[idx, choix[idx]] + tc[idx]
    s = cout[idx, sbs[idx]]
    v = cout[idx].min(1)
    r = {"temps_selecteur_ms": float(sel.mean()), "temps_sbs_ms": float(s.mean()), "temps_vbs_ms": float(v.mean()),
         "fosse_comble": _fosse(s.mean(), sel.mean(), v.mean()), "exact_sans_secours": float(ok[idx, choix[idx]].mean()),
         "choix_optimal": float(np.mean(cout[idx, choix[idx]] <= v * 1.05 + 1e-3)),
         "temps_carac_ms": float(tc[idx].mean())}
    if hyb is not None:
        r["temps_hybride_ms"] = float(hyb[idx].mean())
    if pre is not None:
        tl, okl, B = pre[0][idx], pre[1][idx], pre[2]
        fini = okl & (tl <= B)
        sp = np.where(fini, tl, np.minimum(tl, B) + sel)
        r.update({"temps_presolveur_selecteur_ms": float(sp.mean()), "fosse_comble_presolveur": _fosse(s.mean(), sp.mean(), v.mean()),
                  "resolus_par_presolveur": float(fini.mean())})
    return r


def _pct(x):
    if x is None:
        return "n/a (SBS déjà quasi optimale)"
    return f"{x:.0%}" if x >= 0 else f"{x:.0%} (moins bien que la SBS)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entree", default=os.path.join(RES, "familles.json"))
    ap.add_argument("--modele", default="arbre", choices=["arbre", "foret"],
                    help="arbre : < 0,1 ms par prédiction ; forêt : un peu plus précise mais ~30 fois plus lente à interroger")
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--budget_pre", type=float, default=2.0, help="budget (ms) du pré-solveur Lemke-Howson")
    a = ap.parse_args()
    with open(a.entree, encoding="utf-8") as fh:
        D = json.load(fh)
    jeux = D["jeux"]
    tous = [m for m in ["NashFormer-C", "NashNet-C", "lemke_howson", "pns", "qre", "optimisation", SECOURS]
            if m in D["config"]["methodes"]]
    X = np.array([[j["carac"][f] for f in FEATS] for j in jeux])
    cout_t, ok_t, T0_t = couts(jeux, tous)
    hyb = cout_t[:, tous.index(SECOURS)]                  # portefeuille écrit à la main (référence + secours)
    base = [i for i, m in enumerate(tous) if m != SECOURS]
    methodes = [tous[i] for i in base]                    # candidates du sélecteur
    cout, ok, T0 = cout_t[:, base], ok_t[:, base], T0_t[:, base]
    # coût du sélecteur = calcul des caractéristiques + une prédiction du modèle (mesurée)
    tp = latence(_modele(a.modele).fit(X, np.log1p(cout)), X)
    tc = np.array([j["temps_carac_ms"] for j in jeux]) + tp
    fam = np.array([j["famille"] for j in jeux])
    taille = np.array([j["taille"] for j in jeux])
    print(f"[selecteur] {len(jeux)} jeux, {len(methodes)} méthodes candidates : {', '.join(methodes)} "
          f"(référence : {SECOURS}, portefeuille écrit à la main)")

    out = {"methodes": methodes, "caracteristiques": FEATS, "modele": a.modele, "n_jeux": len(jeux),
           "temps_prediction_ms": tp,
           "temps_hybride_ms": float(hyb.mean())}
    # méthodes seules (sans sélecteur), hybride compris pour comparaison
    out["seules"] = {m: {"temps_ms_avec_secours": float(cout_t[:, i].mean()), "temps_ms_brut": float(T0_t[:, i].mean()),
                         "exact_sans_secours": float(ok_t[:, i].mean())} for i, m in enumerate(tous)}
    out["oracle_repartition"] = {m: float(np.mean(cout.argmin(1) == i)) for i, m in enumerate(methodes)}
    allidx = np.arange(len(jeux))
    il = methodes.index("lemke_howson") if "lemke_howson" in methodes else None
    pre = (T0[:, il], ok[:, il], a.budget_pre) if il is not None else None
    out["budget_presolveur_ms"] = a.budget_pre
    for mode in ("kfold", "famille"):
        choix, sbs = validation(X, cout, ok, tc, methodes, fam, a.modele, mode)
        r = {"global": resume(allidx, choix, sbs, cout, ok, tc, T0, methodes, pre, hyb),
             "sbs_le_plus_frequent": methodes[np.bincount(sbs).argmax()],
             "par_famille": {f: resume(np.flatnonzero(fam == f), choix, sbs, cout, ok, tc, T0, methodes, pre, hyb)
                             for f in np.unique(fam)},
             "par_taille": {str(s): resume(np.flatnonzero(taille == s), choix, sbs, cout, ok, tc, T0, methodes, pre, hyb)
                            for s in np.unique(taille)},
             "choix_par_famille": {f: {m: float(np.mean(choix[fam == f] == i)) for i, m in enumerate(methodes)}
                                   for f in np.unique(fam)}}
        out[mode] = r
        g = r["global"]
        print(f"[selecteur] validation {mode:8s}: sélecteur {g['temps_selecteur_ms']:.1f} ms | "
              f"SBS ({r['sbs_le_plus_frequent']}) {g['temps_sbs_ms']:.1f} ms | oracle {g['temps_vbs_ms']:.1f} ms | "
              f"fossé comblé {_pct(g['fosse_comble'])} | bon choix {g['choix_optimal']:.0%} | "
              f"hybride écrit à la main {g['temps_hybride_ms']:.1f} ms")
        if "temps_presolveur_selecteur_ms" in g:
            print(f"[selecteur]   + pré-solveur LH ({a.budget_pre} ms, résout {g['resolus_par_presolveur']:.0%} des jeux) : "
                  f"{g['temps_presolveur_selecteur_ms']:.1f} ms | fossé comblé {_pct(g['fosse_comble_presolveur'])}")

    # modèle final sur toutes les données + importance des caractéristiques
    final = _modele(a.modele).fit(X, np.log1p(cout))
    imp = getattr(final, "feature_importances_", np.zeros(len(FEATS)))
    out["importance"] = {f: float(v) for f, v in sorted(zip(FEATS, imp), key=lambda t: -t[1])}
    if True:
        # un petit arbre lisible, pour le rapport (explique les grandes règles apprises)
        from sklearn.tree import DecisionTreeClassifier, export_text
        arbre = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(X, cout.argmin(1))
        noms = [methodes[c] for c in arbre.classes_]
        txt = export_text(arbre, feature_names=FEATS, decimals=2)
        for i, nm in enumerate(noms):
            txt = txt.replace(f"class: {arbre.classes_[i]}\n", f"class: {nm}\n")
        out["arbre_lisible"] = txt
        print("[selecteur] règles principales (arbre de profondeur 3, cible = méthode de l'oracle) :\n" + txt)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "selecteur.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(a.runs, "selecteur.pkl"), "wb") as fh:
        pickle.dump({"modele": final, "methodes": methodes, "caracteristiques": FEATS}, fh)
    print(f"[selecteur] -> {os.path.join(RES, 'selecteur.json')} ; modèle -> {os.path.join(a.runs, 'selecteur.pkl')}")


# --------------------------------------------------------------------------- #
# Utilisation : résoudre un jeu avec la méthode choisie (+ filet de sécurité)
# --------------------------------------------------------------------------- #
_CACHE = {}


def resoudre_auto(A, B, nets=None, dev=None, chemin=os.path.join(HERE, "runs", "selecteur.pkl"), presolveur=True):
    """Pré-solveur, puis méthode choisie par le sélecteur, puis secours (hybride). Renvoie (p, q, méthode utilisée)."""
    import bench_methodes as bm
    import evaluate as ev
    import torch
    from nash_solver import lemke_howson
    if chemin not in _CACHE:                       # modèle chargé une seule fois
        with open(chemin, "rb") as fh:
            _CACHE[chemin] = pickle.load(fh)
    S = _CACHE[chemin]
    # 1. pré-solveur : Lemke-Howson avec un petit nombre de pivots (équivalent d'un budget de temps)
    if presolveur:
        try:
            p, q = lemke_howson(A, B, 0, max_pivots=4 * sum(np.shape(A)))
            if ev.eps(A, B, p, q) < EXACT:
                return p, q, "lemke_howson (pré-solveur)"
        except Exception:
            pass
    # 2. caractéristiques -> méthode prédite la plus rapide
    x = caracteristiques(A, B)
    pred = S["modele"].predict(np.array([[x[f] for f in S["caracteristiques"]]]))[0]
    dev = dev or torch.device("cpu")
    for i in np.argsort(pred):
        m = S["methodes"][i]
        if m in ("NashFormer-C", "NashNet-C") and not nets:
            continue
        try:
            p, q = bm.resoudre(m, A, B, nets or {}, dev)
            if ev.eps(A, B, p, q) < EXACT:
                return p, q, m
        except Exception:
            pass
        break
    p, q = bm.resoudre(SECOURS, A, B, nets or {}, dev)
    return p, q, SECOURS + " (secours)"


if __name__ == "__main__":
    main()
