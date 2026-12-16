"""
figures.py - Figures de la partie 2 (écrites dans resultats/donnees/).

Lit resultats/donnees/benchmark.json (evaluate.py) et les journaux d'entraînement
contenus dans runs/*.pt (train.py).

    fig01_courbes_entrainement.png      NashConv (validation et entraînement) au fil des pas
    fig02_epsilon_par_taille.png        epsilon par taille + % d'équilibres exacts
    fig03_raffinement_iteratif.png      epsilon selon le nombre d'itérations T au test
    fig04_temps_par_methode.png         temps par jeu selon la taille et la méthode
    fig05_jeux_classiques.png           prédictions vs équilibres connus (9 jeux célèbres)
    fig06_calibration.png               probabilités prédites vs équilibre exact
    fig07_generalisation_tailles.png    carte (m, n) : epsilon du réseau et % certifiés
    fig08_exemple_jeu.png               un jeu détaillé : matrice, prédiction, équilibre exact
    fig09_supports_essayes.png          systèmes linéaires résolus vs énumération exhaustive
    fig10_ablation.png                  comparaison des pertes / architectures

Usage : python figures.py [--runs runs]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style import C, GRIS, DIVERGENTE, SEQUENTIELLE, TEXTE2, plt, save  # noqa: E402

from chemins import DONNEES as RES, FIGURES  # noqa: E402
LIB = {  # clé -> (libellé, couleur) : une couleur fixe par méthode dans TOUTES les figures
    "uniforme": ("Stratégie uniforme", GRIS),
    "mlp": ("MLP + padding (référence)", C[0]),
    "nf_oneshot": ("NashFormer, 1 passe", C[1]),
    "nf_hybrid": ("NashFormer itératif (T=4)", C[2]),
    "nf_hybrid_T16": ("NashFormer itératif (T=16)", C[3]),
    "nf_hybrid_T16+certif": ("NashFormer + supports top-k", C[4]),
    "nf_hybrid_T16+certif+": ("NashFormer-C (méthode finale)", C[6]),
    "partie1_regret_min": ("partie 1 : optimisation multi-départs", C[5]),
    "lemke_howson": ("Lemke-Howson (référence exacte)", C[7]),
}
RUNS = {"nf_hybrid": ("perte hybride (finale)", C[2]), "nf_regret": ("perte regret seule", C[3]),
        "nf_sup": ("perte supervisée seule", C[4]), "nf_oneshot": ("1 passe (T=1)", C[1]),
        "mlp": ("MLP + padding", C[0])}


def zone_entrainement(ax, R):
    """Zone grise = tailles vues à l'entraînement (rappelé dans le titre de la figure)."""
    ax.axvspan(1.5, 6.5, color="#efefef", zorder=0, label="_zone")
    ax.set_xticks(range(2, 13))


def serie(R, key, field="eps"):
    xs = sorted(int(k) for k in R.get(key, {}))
    return xs, [R[key][str(x)][field] for x in xs]


# --------------------------------------------------------------------------- #
def fig01_entrainement(runs_dir):
    logs = {}
    for k in RUNS:
        f = os.path.join(runs_dir, f"{k}.pt")
        if os.path.exists(f):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            if ck.get("log"):
                logs[k] = np.array(ck["log"], dtype=float)  # (step, nashconv, set, val_nashconv, temps)
    if not logs:
        print("  (aucun journal d'entraînement : fig01 ignorée)")
        return
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))
    for k, L in logs.items():
        lab, col = RUNS[k]
        ax1.plot(L[:, 0], L[:, 3], color=col, label=lab)
        w = max(1, len(L) // 8)
        sm = np.convolve(L[:, 1], np.ones(w) / w, mode="valid")
        ax2.plot(L[w - 1:, 0], sm, color=col, label=lab)
        ax3.plot(L[:, 4] / 60, L[:, 3], color=col, label=lab)
    ax1.set(title="NashConv sur la validation (tailles 2..6)", xlabel="pas d'optimisation", ylabel="NashConv = r1 + r2")
    ax2.set(title="NashConv d'entraînement (moyenne glissante)", xlabel="pas d'optimisation")
    ax3.set(title="Validation selon le temps de calcul", xlabel="minutes")
    for ax in (ax1, ax2, ax3):
        ax.set_yscale("log")
    ax1.legend()
    save(fig, os.path.join(FIGURES, "fig01_courbes_entrainement.png"))


def fig02_epsilon(R):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for a_ in (ax, ax2):
        zone_entrainement(a_, R)
        a_.set_xlabel("taille du jeu n (n x n actions)")
    for key in ["uniforme", "mlp", "nf_oneshot", "nf_hybrid", "nf_hybrid_T16"]:
        if key in R:
            xs, ys = serie(R, key)
            ax.plot(xs, ys, marker="o", color=LIB[key][1], label=LIB[key][0])
    ax.set_yscale("log")
    ax.set(ylabel="epsilon moyen (regret max, gains dans [0, 1])", title="Prédiction directe du réseau (zone grise = tailles d'entraînement)")
    ax.legend(loc="lower right")
    for key in ["nf_hybrid_T16", "nf_hybrid_T16+certif", "nf_hybrid_T16+certif+", "partie1_regret_min", "lemke_howson"]:
        if key in R:
            xs, ys = serie(R, key, "solved@1e-6")
            ax2.plot(xs, [100 * y for y in ys], marker="o", color=LIB[key][1], label=LIB[key][0],
                     lw=3 if key.endswith("certif+") else 2)
    ax2.set(ylim=(0, 104), ylabel="% de jeux résolus exactement (epsilon < 1e-6)",
            title="Équilibres exacts : réseau + certification (partie 1)")
    ax2.legend(loc="lower left")
    save(fig, os.path.join(FIGURES, "fig02_epsilon_par_taille.png"))


def fig03_raffinement(B):
    if "raffinement" not in B:
        return
    Rf = B["raffinement"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (n, ys) in enumerate(Rf["eps"].items()):
        ax.plot(Rf["T"], ys, marker="o", color=C[i], label=f"{n}x{n}" + ("  (jamais vu)" if int(n) > 6 else ""))
    ax.axvline(4, color=GRIS, ls=":", lw=1)
    ax.text(4.2, 0.98, "T d'entraînement", transform=ax.get_xaxis_transform(), fontsize=7.5, color=TEXTE2, va="top")
    ax.set(xscale="log", yscale="log", xlabel="nombre d'itérations T au test (poids partagés)",
           ylabel="epsilon moyen", title="Raffinement itératif : plus d'itérations = meilleur équilibre")
    ax.set_xticks(Rf["T"], [str(t) for t in Rf["T"]])
    ax.legend()
    save(fig, os.path.join(FIGURES, "fig03_raffinement_iteratif.png"))


def fig04_temps(R):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for key in ["mlp", "nf_hybrid_T16", "nf_hybrid_T16+certif+", "partie1_regret_min", "lemke_howson"]:
        if key in R:
            xs, ys = serie(R, key, "time_ms")
            ax.plot(xs, ys, marker="o", color=LIB[key][1], label=LIB[key][0])
    zone_entrainement(ax, R)
    ax.set(yscale="log", xlabel="taille du jeu n", ylabel="temps moyen par jeu (ms, échelle log)",
           title="Coût de calcul par jeu (zone grise = tailles d'entraînement)")
    ax.legend(fontsize=7.5)
    save(fig, os.path.join(FIGURES, "fig04_temps_par_methode.png"))


def fig05_classiques(B):
    cl = B.get("classiques")
    if not cl:
        return
    noms = list(cl)
    ncol = 3
    nrow = int(np.ceil(len(noms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.1 * nrow))
    for ax, nom in zip(axes.flat, noms):
        d = cl[nom]
        pred = np.r_[d["p"], d["q"]]
        cert = np.r_[d["p_cert"], d["q_cert"]]
        # équilibre connu le plus proche de la prédiction
        eqs = [np.r_[e[0], e[1]] for e in d["eqs_connus"]]
        ref = min(eqs, key=lambda e: np.abs(e - pred).sum())
        m = len(d["p"])
        x = np.arange(len(pred))
        ax.bar(x - 0.27, ref, 0.26, color=GRIS, label="équilibre connu le + proche")
        ax.bar(x, pred, 0.26, color=C[0], label="réseau seul")
        ax.bar(x + 0.27, cert, 0.26, color=C[6], label="après certification")
        ax.axvline(m - 0.5, color="#bbbbbb", lw=1)
        ax.set_xticks(x, [f"p{i + 1}" for i in range(m)] + [f"q{j + 1}" for j in range(len(d["q"]))], fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ok = "exact" if d["certifie"] else "non certifié"
        ax.set_title(f"{nom.replace('_', ' ')}  (eps réseau = {max(d['eps'], 0):.3f}, {ok})", fontsize=9)
    for ax in list(axes.flat)[len(noms):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Jeux classiques à équilibres connus : stratégies prédites (p : joueur 1, q : joueur 2)", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    save(fig, os.path.join(FIGURES, "fig05_jeux_classiques.png"))


def fig06_calibration(B):
    cal = np.array(B.get("calibration", []))
    if len(cal) == 0:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    vu = cal[:, 2] <= 6
    for mask, col, lab in ((vu, C[0], "tailles vues (2..6)"), (~vu, C[1], "tailles jamais vues (> 6)")):
        ax1.scatter(cal[mask, 1], cal[mask, 0], s=7, alpha=0.35, color=col, label=lab, lw=0)
    ax1.plot([0, 1], [0, 1], color="#191919", lw=1, ls="--")
    ax1.set(xlabel="probabilité dans l'équilibre exact (certifié)", ylabel="probabilité prédite par le réseau",
            title="Probabilités prédites vs exactes", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax1.set_aspect("equal")
    ax1.legend(markerscale=3, loc="upper left")
    err = np.abs(cal[:, 0] - cal[:, 1])
    bins = np.logspace(-8, 0, 41)
    ax2.hist(np.clip(err[vu], 1e-8, 1), bins=bins, color=C[0], alpha=0.75, label="tailles vues")
    ax2.hist(np.clip(err[~vu], 1e-8, 1), bins=bins, color=C[1], alpha=0.75, label="tailles jamais vues")
    ax2.set(xscale="log", xlabel="|p prédit - p exact| par action (≤ 1e-8 regroupé à gauche)",
            ylabel="nombre d'actions", title=f"Erreur par action : médiane {np.median(err):.1e}")
    ax2.legend()
    save(fig, os.path.join(FIGURES, "fig06_calibration.png"))


def fig07_grille(B):
    G = B.get("grille")
    if not G:
        return
    t = G["tailles"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, key, cmap, titre, fmt in (
            (axes[0], "eps", SEQUENTIELLE, "epsilon moyen du réseau seul (T=16)", "{:.3f}"),
            (axes[1], "certifies", SEQUENTIELLE, "% de jeux certifiés exacts (supports top-k)", "{:.0%}")):
        M = np.array(G[key])
        im = ax.imshow(M, cmap=cmap, origin="lower", extent=(t[0] - .5, t[-1] + .5, t[0] - .5, t[-1] + .5))
        lo_, hi_ = M.min(), max(M.max(), M.min() + 1e-12)
        for i, m in enumerate(t):
            for j, n in enumerate(t):
                v = M[i, j]
                ax.text(n, m, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="white" if (v - lo_) / (hi_ - lo_) > 0.55 else "#191919")
        ax.add_patch(plt.Rectangle((1.5, 1.5), 5, 5, fill=False, ec=C[1], lw=2.5))
        ax.set(xlabel="n (actions du joueur 2)", ylabel="m (actions du joueur 1)", title=titre)
        ax.set_xticks(t)
        ax.set_yticks(t)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Généralisation à des tailles jamais vues (cadre orange = tailles d'entraînement ; "
                 f"{G['jeux_par_case']} jeux par case)", y=1.0)
    save(fig, os.path.join(FIGURES, "fig07_generalisation_tailles.png"))


def fig08_exemple(B):
    E = B.get("exemple")
    if not E:
        return
    A, Bm = np.array(E["A"]), np.array(E["B"])
    m, n = A.shape
    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(2, 3, height_ratios=[4, 1.3], width_ratios=[4, 4, 1.5], hspace=0.15, wspace=0.1)
    for k, (M, titre) in enumerate(((A, "gains joueur 1 (A)"), (Bm, "gains joueur 2 (B)"))):
        ax = fig.add_subplot(gs[0, k])
        v = np.abs(M).max()
        ax.imshow(M, cmap=DIVERGENTE, vmin=-v, vmax=v, aspect="auto")
        for i in range(m):
            for j in range(n):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7)
        for i in np.flatnonzero(np.array(E["p_exact"]) > 1e-9):
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), n, 1, fill=False, ec=C[0], lw=2))
        for j in np.flatnonzero(np.array(E["q_exact"]) > 1e-9):
            ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, m, fill=False, ec=C[1], lw=1.5, ls="--"))
        ax.set_title(titre)
        ax.set_xticks(range(n), [f"c{j + 1}" for j in range(n)], fontsize=7)
        ax.set_yticks(range(m), [f"l{i + 1}" for i in range(m)], fontsize=7)
        ax.grid(False)
        if k == 1:
            continue
        axq = fig.add_subplot(gs[1, k])
        x = np.arange(n)
        axq.bar(x - 0.2, E["q"], 0.38, color=C[1], label="q prédit")
        axq.bar(x + 0.2, E["q_exact"], 0.38, color="#7a3510", label="q exact")
        axq.set_xlim(-0.5, n - 0.5)
        axq.set_xticks([])
        axq.set_ylim(0, 1)
        axq.legend(ncol=2, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    axp = fig.add_subplot(gs[0, 2])
    y = np.arange(m)
    axp.barh(y - 0.2, E["p"], 0.38, color=C[0], label="p prédit")
    axp.barh(y + 0.2, E["p_exact"], 0.38, color="#0d3d73", label="p exact")
    axp.set_ylim(m - 0.5, -0.5)
    axp.set_xlim(0, 1)
    axp.set_yticks([])
    axp.legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Exemple {m}x{n} jamais vu : réseau seul eps = {E['eps_reseau']:.2e}  ->  "
                 f"après certification eps = {E['eps_exact']:.1e}  (cadres = support exact)", y=0.96)
    save(fig, os.path.join(FIGURES, "fig08_exemple_jeu.png"))


def fig09_supports(R, B):
    key = "nf_hybrid_T16+certif"
    if key not in R:
        return
    xs, tries = serie(R, key, "supports_essayes")
    _, tot = serie(R, key, "supports_enum_total")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    w = 0.38
    ax1.bar(np.array(xs) - w / 2, tot, w, color=GRIS, label="énumération exhaustive (partie 1)")
    ax1.bar(np.array(xs) + w / 2, tries, w, color=C[6], label="supports proposés par le réseau")
    ax1.set(yscale="log", xlabel="taille du jeu n", ylabel="systèmes linéaires (échelle log)",
            title="Nombre de systèmes d'indifférence à résoudre")
    ax1.set_xticks(xs)
    ax1.legend()
    S = B.get("supports_essayes", {})
    if S:
        data = [S[str(x)] for x in xs if str(x) in S]
        ax2.boxplot(data, positions=[x for x in xs if str(x) in S], widths=0.5, showfliers=True,
                    medianprops={"color": C[6], "lw": 2}, flierprops={"markersize": 3})
        ax2.set(yscale="log", xlabel="taille du jeu n", ylabel="systèmes essayés par jeu",
                title="Distribution par jeu (certification top-k)")
    save(fig, os.path.join(FIGURES, "fig09_supports_essayes.png"))


def fig10_ablation(R):
    variantes = [("mlp", "MLP\npadding", C[0]), ("nf_oneshot", "NashFormer\n1 passe", C[1]),
                 ("nf_sup_T16", "perte\nsupervisée", C[4]), ("nf_regret_T16", "perte\nregret", C[3]),
                 ("nf_hybrid_T16", "perte hybride\n(finale)", C[2])]
    variantes = [v for v in variantes if v[0] in R]
    if not variantes:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(variantes))
    for j, (grp, sel) in enumerate((("tailles vues (2..6)", lambda n: n <= 6), ("tailles jamais vues (> 6)", lambda n: n > 6))):
        vals = []
        for k, *_ in variantes:
            ys = [v["eps"] for n, v in R[k].items() if sel(int(n))]
            vals.append(np.mean(ys) if ys else np.nan)
        ax1.bar(x + (j - 0.5) * 0.38, vals, 0.38, color=[GRIS, "#555555"][j], label=grp)
    ax1.set_xticks(x, [v[1] for v in variantes], fontsize=8)
    ax1.set(yscale="log", ylabel="epsilon moyen", title="Ablation : architecture et fonction de perte")
    ax1.legend()
    if variantes[0][0] == "mlp":
        ax1.text(0.19, 0.02, "impossible\n(taille fixe)", transform=ax1.get_xaxis_transform(), ha="center",
                 fontsize=7.5, color=TEXTE2)
    for k, lab, col in (("nf_regret_T16+certif", "perte regret + certification", C[3]),
                        ("nf_hybrid_T16+certif", "perte hybride + certification", C[2])):
        if k in R:
            xs, ys = serie(R, k, "certifies")
            ax2.plot(xs, [100 * y for y in ys], marker="o", color=col, label=lab)
    zone_entrainement(ax2, R)
    ax2.set(ylim=(0, 104), xlabel="taille du jeu n", ylabel="% certifiés (supports top-k seuls)",
            title="La perte hybride situe mieux le support (zone grise = entraînement)")
    ax2.legend(loc="lower left")
    save(fig, os.path.join(FIGURES, "fig10_ablation.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    a = ap.parse_args()
    path = os.path.join(RES, "benchmark.json")
    if not os.path.exists(path):
        sys.exit("resultats/donnees/benchmark.json introuvable : lancer d'abord evaluate.py")
    with open(path, encoding="utf-8") as f:
        Bj = json.load(f)
    R = Bj["par_taille"]
    print("Figures de la partie 2")
    fig01_entrainement(a.runs)
    fig02_epsilon(R)
    fig03_raffinement(Bj)
    fig04_temps(R)
    fig05_classiques(Bj)
    fig06_calibration(Bj)
    fig07_grille(Bj)
    fig08_exemple(Bj)
    fig09_supports(R, Bj)
    fig10_ablation(R)
