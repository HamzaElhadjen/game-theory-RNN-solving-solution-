"""
figures_partie4.py - Figures de la partie 2 (resultats/donnees/).

    fig17_galerie_familles.png    IV.1 : un exemple de chaque famille (gains du joueur 1 + équilibre exact)
    fig18_familles_exact.png      IV.1 : % d'équilibres exacts, famille x méthode (toutes tailles)
    fig19_familles_taille.png     IV.1 : % exacts selon la taille, une vignette par famille
    fig20_familles_temps.png      IV.1 : temps par famille et par méthode (plus grande taille)
    fig21_ablation.png            IV.2 : ce que coûte le retrait de chaque composant
    fig22_ablation_test.png       IV.2 : itérations au test, niveaux de certification, équivariance
    fig23_selecteur.png           IV.3 : temps moyen : méthodes seules, SBS, sélecteur, oracle
    fig24_selecteur_choix.png     IV.3 : méthodes choisies par famille + caractéristiques utiles

Usage : python figures_partie4.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style import C, GRIS, SEQUENTIELLE, TEXTE, TEXTE2, plt, save  # noqa: E402

from chemins import DONNEES as RES, FIGURES  # noqa: E402
# méthode -> (libellé, couleur) : mêmes couleurs que la figure 11 quand la méthode y figure
METH = {
    "NashFormer": ("NashFormer (réseau seul)", C[2]),
    "NashFormer-C": ("NashFormer-C (v1)", C[1]),
    "NashNet-C": ("NashNet-C (v2)", C[6]),
    "lemke_howson": ("Lemke-Howson", C[7]),
    "pns": ("PNS", C[4]),
    "qre": ("Homotopie QRE", "#555555"),
    "optimisation": ("Optimisation (partie 1)", C[5]),
    "hybride": ("Hybride (partie 1)", C[0]),
}
NOM_FAM = {"uniforme": "uniforme", "somme_nulle": "somme nulle", "coordination": "coordination",
           "quasi_conflit": "quasi-conflit", "blotto": "Colonel Blotto", "congestion": "congestion",
           "cyclique": "cyclique (Shapley)", "support_complet": "support complet", "effort_minimum": "effort minimum",
           "dilemme_voyageur": "dilemme du voyageur", "hotelling": "Hotelling", "dominance": "dominance"}
VUE = {"oui": "", "partiel": " (~)", "non": " *"}


def _load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print(f"  (absent : {name}, figures correspondantes ignorées)")
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _fam_label(f, vue):
    return NOM_FAM.get(f, f) + VUE.get(vue.get(f, "oui"), "")


# --------------------------------------------------------------------------- #
# IV.1 Familles
# --------------------------------------------------------------------------- #
def fig_galerie(taille=6, seed=3):
    """Un jeu de chaque famille : gains du joueur 1 (couleur) et équilibre exact (barres p à gauche, q en haut)."""
    import gamut
    from nash_solver import solve
    from style import DIVERGENTE
    fams = list(gamut.FAMILLES)
    nc = 6
    nr = int(np.ceil(len(fams) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.35 * nc, 3.0 * nr), squeeze=False, gridspec_kw={"hspace": 0.45})
    for k, fam in enumerate(fams):
        ax = axs[k // nc][k % nc]
        A, B = gamut.jeux(fam, 1, taille, seed=seed)[0]
        p, q = solve(A, B)
        An = (A - A.mean()) / max(np.abs(A - A.mean()).max(), 1e-12)
        ax.imshow(An, cmap=DIVERGENTE, vmin=-1, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for i, v in enumerate(p):     # probabilités du joueur 1 : barres à gauche
            if v > 1e-9:
                ax.add_patch(plt.Rectangle((-0.5 - 0.9 * v, i - 0.35), 0.9 * v, 0.7, color=C[0], clip_on=False))
        for j, v in enumerate(q):     # probabilités du joueur 2 : barres en haut
            if v > 1e-9:
                ax.add_patch(plt.Rectangle((j - 0.35, -0.5 - 0.9 * v), 0.7, 0.9 * v, color=C[1], clip_on=False))
        ax.set_xlim(-1.5, taille - 0.5)
        ax.set_ylim(taille - 0.5, -1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        sup = f"support {int((p > 1e-9).sum())}x{int((q > 1e-9).sum())}"
        ax.set_title(f"{NOM_FAM.get(fam, fam)}{VUE.get(gamut.FAMILLES[fam], '')}\n{sup}", fontsize=8.5)
    for k in range(len(fams), nr * nc):
        axs[k // nc][k % nc].axis("off")
    fig.suptitle(f"Les 12 familles de jeux ({taille}x{taille}) : gains du joueur 1 (bleu < 0 < orange), "
                 "équilibre exact p (barres bleues) et q (barres orange) ; * = jamais vue à l'entraînement",
                 fontweight="bold", fontsize=10, y=0.99)
    save(fig, os.path.join(FIGURES, "fig17_galerie_familles.png"))


def fig_familles(D):
    cfg, R = D["config"], D["resume"]
    fams, meths, tailles = cfg["familles"], cfg["methodes"], cfg["tailles"]
    vue = cfg["vue_entrainement"]

    # fig18 : carte famille x méthode (% exacts, moyenne sur les tailles)
    M = np.full((len(fams), len(meths)), np.nan)
    for i, f in enumerate(fams):
        for j, m in enumerate(meths):
            v = [R[f][str(s)][m]["exact"] for s in tailles if m in R.get(f, {}).get(str(s), {})]
            if v:
                M[i, j] = 100 * np.mean(v)
    fig, ax = plt.subplots(figsize=(1.05 * len(meths) + 3.2, 0.42 * len(fams) + 1.6))
    im = ax.imshow(M, cmap=SEQUENTIELLE, vmin=0, vmax=100, aspect="auto")
    for i in range(len(fams)):
        for j in range(len(meths)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 60 else TEXTE)
    ax.set_xticks(range(len(meths)), [METH.get(m, (m,))[0] for m in meths], rotation=30, ha="right")
    ax.set_yticks(range(len(fams)), [_fam_label(f, vue) for f in fams])
    ax.grid(False)
    ax.set_title(f"Équilibres exacts (%) par famille de jeux, moyenne sur les tailles {tailles}\n"
                 "* famille jamais vue à l'entraînement, (~) proche d'une famille vue", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="% exacts (ε < 1e-6)")
    save(fig, os.path.join(FIGURES, "fig18_familles_exact.png"))

    # fig19 : vignettes par famille, % exacts selon la taille
    show = [m for m in ("NashFormer", "NashFormer-C", "NashNet-C", "lemke_howson", "pns", "hybride") if m in meths]
    nc = 4
    nr = int(np.ceil(len(fams) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.1 * nc, 2.35 * nr), sharex=True, sharey=True, squeeze=False)
    for k, f in enumerate(fams):
        ax = axs[k // nc][k % nc]
        for r, m in enumerate(reversed(show)):   # du plus épais (dessous) au plus fin (dessus) : courbes superposées visibles
            y = [100 * R[f][str(s)][m]["exact"] if m in R[f].get(str(s), {}) else np.nan for s in tailles]
            ax.plot(tailles, y, "-o", color=METH[m][1], label=METH[m][0], lw=1.2 + 0.5 * (len(show) - 1 - r),
                    ms=3 + 0.5 * (len(show) - 1 - r))
        ax.set_xscale("log", base=2)
        ax.set_xticks(tailles, [str(s) for s in tailles])
        ax.minorticks_off()
        ax.set_ylim(-5, 105)
        ax.set_title(_fam_label(f, vue), fontsize=9.5)
    for k in range(len(fams), nr * nc):
        axs[k // nc][k % nc].axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("taille n (jeux n x n)")
    for row in axs:
        row[0].set_ylabel("% exacts")
    h, lab = axs[0][0].get_legend_handles_labels()
    h, lab = h[::-1], lab[::-1]
    fig.legend(h, lab, loc="upper center", ncol=len(show), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Généralisation à des familles de jeux structurés (GAMUT) : * = jamais vue à l'entraînement",
                 y=1.06, fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, os.path.join(FIGURES, "fig19_familles_taille.png"))

    # fig20 : temps (plus grande taille) par famille, une ligne par famille, un point par méthode
    s = str(tailles[-1])
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(fams) + 1.4))
    for j, m in enumerate(meths):
        x = [R[f][s][m]["temps_ms"] if m in R[f].get(s, {}) else np.nan for f in fams]
        ok = [R[f][s][m]["exact"] if m in R[f].get(s, {}) else np.nan for f in fams]
        y = np.arange(len(fams)) + (j - (len(meths) - 1) / 2) * 0.08
        ax.scatter(x, y, s=34, color=METH.get(m, (m, GRIS))[1], label=METH.get(m, (m,))[0], zorder=3,
                   edgecolor="white", linewidth=1)
        bad = [i for i, o in enumerate(ok) if o is not None and not np.isnan(o) and o < 0.5]
        ax.scatter(np.array(x)[bad], y[bad], s=70, facecolor="none", edgecolor=TEXTE2, linewidth=0.8, zorder=2)
    ax.set_xscale("log")
    ax.set_yticks(range(len(fams)), [_fam_label(f, vue) for f in fams])
    ax.invert_yaxis()
    ax.set_xlabel("temps moyen par jeu (ms, échelle log) ; cercle vide = moins de 50 % d'exacts")
    ax.set_title(f"Temps de résolution par famille ({s}x{s}, un jeu à la fois)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, os.path.join(FIGURES, "fig20_familles_temps.png"))


# --------------------------------------------------------------------------- #
# IV.2 Ablation
# --------------------------------------------------------------------------- #
ABL = {"complet": ("Méthode complète (3 graines)", C[0]), "sans_equivariance": ("sans équivariance", C[1]),
       "sans_attention": ("sans attention (couches échangeables)", C[2]),
       "sans_raffinement": ("sans raffinement itératif (T = 1)", C[3]), "regret_seul": ("perte regret seule", C[4]),
       "supervise_seul": ("perte supervisée seule", C[5])}


def fig_ablation(D):
    V, tailles = D["variantes"], [str(s) for s in D["config"]["tailles"]]
    noms = [k for k in ABL if k == "complet" and "complet_moyenne" in D or k in V]

    def val(k, s, m):
        if k == "complet":
            return D["complet_moyenne"][s][m]
        return [V[k]["par_taille"][s][m], 0.0]

    fig, axs = plt.subplots(1, 2, figsize=(12, 0.55 * len(noms) * len(tailles) / 2 + 2.2), sharey=True)
    hauteur = 0.8 / len(tailles)
    for ax, (m, titre, fmt) in zip(axs, [("eps", "ε moyen du réseau seul (plus bas = mieux)", "{:.3f}"),
                                         ("exact_certifie", "% exacts après certification (plus haut = mieux)",
                                          "{:.0%}")]):
        for t, s in enumerate(tailles):
            y = np.arange(len(noms)) + (t - (len(tailles) - 1) / 2) * hauteur
            v = np.array([val(k, s, m) for k in noms])
            col = SEQUENTIELLE(0.35 + 0.6 * t / max(1, len(tailles) - 1))
            ax.barh(y, v[:, 0], height=hauteur * 0.85, color=col, xerr=v[:, 1], label=f"{s}x{s}",
                    error_kw={"ecolor": TEXTE, "lw": 1, "capsize": 2})
            for yy, x, dx in zip(y, v[:, 0], v[:, 1]):
                ax.text(x + dx, yy, " " + fmt.format(x), va="center", fontsize=6.5, color=TEXTE2)
        if "complet" in noms:
            ax.axhspan(-0.5, 0.5, color=C[0], alpha=0.06, zorder=0)
        ax.set_title(titre, loc="left")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.12)
    axs[0].set_yticks(range(len(noms)), [ABL[k][0] for k in noms])
    axs[0].invert_yaxis()
    axs[1].set_xlim(0, 1.15)
    axs[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    axs[1].legend(title="taille du jeu", loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Ablation : on retire UN composant à la fois (barres d'erreur = écart-type sur 3 graines du modèle complet)",
                 fontweight="bold", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    save(fig, os.path.join(FIGURES, "fig21_ablation.png"))

    # fig22 : ablations au test + équivariance
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    if "iterations_test" in D:
        it = D["iterations_test"]
        for t, (s, e) in enumerate(it["eps"].items()):
            axs[0].plot(it["T"], e, "-o", color=SEQUENTIELLE(0.35 + 0.6 * t / max(1, len(it["eps"]) - 1)),
                        label=f"{s}x{s}")
        axs[0].set_xscale("log", base=2)
        axs[0].set_xticks(it["T"], [str(x) for x in it["T"]])
        axs[0].minorticks_off()
        axs[0].axvline(4, color=GRIS, ls=":", lw=1)
        axs[0].text(4, axs[0].get_ylim()[1], " T entraînement", fontsize=7, color=TEXTE2, va="top")
        axs[0].set_xlabel("itérations T au test")
        axs[0].set_ylabel("ε moyen du réseau")
        axs[0].set_title("Raffinement : plus d'itérations au test", loc="left")
        axs[0].legend()
    if "certification" in D:
        ce = D["certification"]
        niveaux = [("aucune", "aucune (réseau seul)"), ("supports_topk", "supports top-k"),
                   ("topk_plus_lbfgs", "top-k + L-BFGS (finale)")]
        x = np.arange(len(ce))
        w = 0.8 / len(niveaux)
        for k, (cle, lab) in enumerate(niveaux):
            v = [ce[s][cle] for s in ce]
            axs[1].bar(x + (k - 1) * w, v, w * 0.9, color=[GRIS, C[3], C[6]][k], label=lab)
        axs[1].set_xticks(x, [f"{s}x{s}" for s in ce])
        axs[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        axs[1].set_ylim(0, 1.32)
        axs[1].set_yticks([0, .25, .5, .75, 1])
        axs[1].set_title("Certification : % d'équilibres exacts", loc="left")
        axs[1].legend(loc="upper left", fontsize=7, ncol=2)
        axs[1].grid(axis="x", visible=False)
    noms = [k for k in V]
    eq = [max(V[k]["equivariance"], 1e-9) for k in noms]
    cols = [ABL.get(k.split("_s")[0] if k.startswith("complet") else k, ("", C[0]))[1] for k in noms]
    axs[2].barh(range(len(noms)), eq, color=cols)
    axs[2].set_xscale("log")
    axs[2].set_yticks(range(len(noms)), [k.replace("_", " ") for k in noms], fontsize=8)
    axs[2].invert_yaxis()
    axs[2].axvline(1e-5, color=GRIS, ls=":", lw=1)
    axs[2].set_xlabel("écart max. de prédiction si on permute les actions")
    axs[2].set_title("Équivariance mesurée (8x8)", loc="left")
    axs[2].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, os.path.join(FIGURES, "fig22_ablation_test.png"))


# --------------------------------------------------------------------------- #
# IV.3 Sélecteur
# --------------------------------------------------------------------------- #
def fig_selecteur(S):
    meths = S["methodes"]
    lignes = [(METH[m][0], S["seules"][m]["temps_ms_avec_secours"], METH[m][1]) for m in meths]
    lignes.sort(key=lambda t: -t[1])
    g1, g2 = S["kfold"]["global"], S["famille"]["global"]
    lignes += [(f"SBS : meilleure méthode unique ({S['kfold']['sbs_le_plus_frequent']})", g1["temps_sbs_ms"], GRIS),
               ("Hybride (partie 1) : portefeuille écrit à la main", g1.get("temps_hybride_ms", np.nan), C[0]),
               ("Sélecteur appris (validation croisée)", g1["temps_selecteur_ms"], C[3]),
               ("Sélecteur appris (famille jamais vue)", g2["temps_selecteur_ms"], C[3])]
    if "temps_presolveur_selecteur_ms" in g1:
        lignes += [(f"Pré-solveur LH ({S.get('budget_presolveur_ms', 2)} ms) + sélecteur (SATzilla)",
                    g1["temps_presolveur_selecteur_ms"], C[3])]
    lignes += [("Oracle (meilleure méthode de chaque jeu)", g1["temps_vbs_ms"], TEXTE)]
    # le jaune (libre dans la palette des méthodes) marque le sélecteur ; hachures = variantes
    hach = {"Sélecteur appris (famille jamais vue)": "///", "Pré-solveur": "..."}
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.36 * len(lignes) + 1.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    y = np.arange(len(lignes))
    bars = ax.barh(y, [t[1] for t in lignes], color=[t[2] for t in lignes], height=0.7)
    for b, t in zip(bars, lignes):
        for cle, h in hach.items():
            if t[0].startswith(cle):
                b.set_hatch(h)
                b.set_edgecolor("white")
    for yy, t in zip(y, lignes):
        ax.text(t[1], yy, f" {t[1]:.1f} ms", va="center", fontsize=7.5, color=TEXTE2)
    ax.set_yticks(y, [t[0] for t in lignes])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axhline(len(meths) - 0.5, color=GRIS, lw=0.8)
    ax.set_xlabel("temps moyen par jeu, filet de sécurité et calcul des caractéristiques compris (ms, log)")
    pc = lambda x: "non défini" if x is None else (f"{x:.0%}" if x >= 0 else "négatif")  # noqa: E731
    ax.set_title("Coût moyen par jeu (toujours exact grâce au secours)", loc="left")
    fig.suptitle(f"Sélecteur appris : fossé SBS → oracle comblé à {pc(g1['fosse_comble'])} (familles vues), "
                 f"{pc(g2['fosse_comble'])} (famille jamais vue)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    ax.grid(axis="y", visible=False)
    # par taille : sélecteur vs SBS vs oracle
    ax = axs[1]
    pt = S["kfold"]["par_taille"]
    ts = sorted(pt, key=int)
    for cle, lab, col, st in (("temps_sbs_ms", "SBS", GRIS, "-"), ("temps_selecteur_ms", "sélecteur", C[3], "-"),
                              ("temps_presolveur_selecteur_ms", "pré-solveur + sélecteur", C[3], "--"),
                              ("temps_hybride_ms", "hybride (écrit à la main)", C[0], "-"),
                              ("temps_vbs_ms", "oracle", TEXTE, "-")):
        if cle in pt[ts[0]]:
            ax.plot([int(t) for t in ts], [pt[t][cle] for t in ts], st, marker="o", color=col, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([int(t) for t in ts], ts)
    ax.minorticks_off()
    ax.set_xlabel("taille n")
    ax.set_ylabel("temps moyen (ms)")
    ax.set_title("Selon la taille du jeu", loc="left")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, os.path.join(FIGURES, "fig23_selecteur.png"))

    # fig24 : méthodes choisies par famille + importance des caractéristiques
    ch = S["kfold"]["choix_par_famille"]
    fams = list(ch)
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.38 * len(fams) + 1.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    left = np.zeros(len(fams))
    for m in meths:
        v = np.array([ch[f][m] for f in fams])
        if v.sum() == 0:
            continue
        ax.barh(range(len(fams)), v, left=left, color=METH[m][1], label=METH[m][0], height=0.7,
                edgecolor="white", linewidth=1)
        left += v
    ax.set_yticks(range(len(fams)), [NOM_FAM.get(f, f) for f in fams])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0, 1)
    ax.set_title("Méthode choisie par le sélecteur, par famille", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, fontsize=7)
    ax.grid(axis="y", visible=False)
    ax = axs[1]
    imp = list(S["importance"].items())[:10]
    ax.barh(range(len(imp)), [v for _, v in imp], color=C[0], height=0.65)
    ax.set_yticks(range(len(imp)), [k for k, _ in imp])
    ax.invert_yaxis()
    ax.set_xlabel("importance dans le modèle du sélecteur")
    ax.set_title("Caractéristiques les plus utiles", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, os.path.join(FIGURES, "fig24_selecteur_choix.png"))


def main():
    os.makedirs(RES, exist_ok=True)
    sys.path.insert(0, os.path.join(HERE, "..", "partie1"))
    fig_galerie()
    D = _load("familles.json")
    if D:
        fig_familles(D)
    A = _load("ablation.json")
    if A and A.get("variantes"):
        fig_ablation(A)
    S = _load("selecteur.json")
    if S:
        fig_selecteur(S)


if __name__ == "__main__":
    main()
