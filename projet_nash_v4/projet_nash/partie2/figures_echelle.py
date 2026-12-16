"""
figures_extensions.py - Figures des améliorations A, B, C, D (resultats/donnees/).

    fig11_passage_echelle.png        A : epsilon, % exacts et temps de 2x2 à 100x100, toutes méthodes
    fig12_portefeuille.png           B+C : quel réseau gagne selon la taille, gain du raffinement au test
    fig13_curriculum.png             A : NashConv sur les grandes tailles pendant l'entraînement
    fig14_multi_equilibres.png       D : rappel des équilibres selon le nombre d'échantillons
    fig15_exemple_multi.png          D : un jeu 3x3 à plusieurs équilibres, ceux trouvés par le réseau

Usage : python figures_extensions.py [--runs runs]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style import C, GRIS, TEXTE2, plt, save  # noqa: E402

from chemins import DONNEES as RES, FIGURES  # noqa: E402
METH = {  # clé -> (libellé, couleur, épaisseur, style)
    "uniforme": ("Stratégie uniforme", GRIS, 1.5, ":"),
    "nf_hybrid": ("NashFormer (entraîné 2..6)", C[2], 1.8, "-"),
    "nf_large": ("NashFormer + curriculum (A)", C[3], 1.8, "-"),
    "gnn_large": ("NashGNN + curriculum (B)", C[4], 1.8, "-"),
    "portefeuille+R": ("Portefeuille + raffinement (B+C)", C[1], 2.2, "-"),
    "NashNet-C": ("NashNet-C : + certification (finale)", C[6], 3.0, "-"),
    "lemke_howson": ("Lemke-Howson", C[7], 1.5, "--"),
    "partie1_hybride": ("partie 1 : hybride certifié", C[0], 1.5, "--"),
    "partie1_qre": ("partie 1 : homotopie QRE", "#555555", 1.5, "--"),
    "partie1_optimisation": ("partie 1 : optimisation multi-départs", C[5], 1.5, "--"),
}


def _load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print(f"  ({name} absent : figure ignorée)")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fig11_echelle():
    E = _load("echelle.json")
    if not E:
        return
    R = E["methodes"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for k, (lab, col, lw, ls) in METH.items():
        if k not in R:
            continue
        xs = [int(x) for x in R[k] if R[k][x]["eps"] is not None]
        if not xs:
            continue
        axes[0].plot(xs, [max(R[k][str(x)]["eps"], 1e-12) for x in xs], marker="o", ms=4, color=col, lw=lw, ls=ls, label=lab)
        axes[1].plot(xs, [100 * R[k][str(x)]["exact"] for x in xs], marker="o", ms=4, color=col, lw=lw, ls=ls, label=lab)
        if k != "uniforme":
            axes[2].plot(xs, [max(R[k][str(x)]["time_ms"], 1e-3) for x in xs], marker="o", ms=4, color=col, lw=lw, ls=ls,
                         label=lab)
    from matplotlib.ticker import NullFormatter
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(E["tailles"], [str(t) for t in E["tailles"]])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.axvspan(1.8, 6.5, color="#efefef", zorder=0)
        ax.set_xlabel("taille du jeu n (n x n), échelle log")
    axes[0].set(yscale="log", ylabel="epsilon moyen (regret max, gains dans [0, 1])",
                title="Qualité de l'équilibre (plancher 1e-12)")
    axes[1].set(ylim=(-2, 104), ylabel="% d'équilibres exacts (eps < 1e-6)", title="Équilibres exacts")
    axes[2].set(yscale="log", ylabel="temps moyen par jeu (ms)", title="Temps de calcul")
    axes[1].legend(fontsize=7.2, loc="lower left")
    fig.suptitle(f"Passage à l'échelle de 2x2 à {max(E['tailles'])}x{max(E['tailles'])} "
                 f"({E['n_par_taille']} jeux par taille, {E['device']}) ; zone grise = tailles étiquetées d'entraînement",
                 y=1.02)
    save(fig, os.path.join(FIGURES, "fig11_passage_echelle.png"))


def fig12_portefeuille():
    E = _load("echelle.json")
    if not E or not E.get("gagnant"):
        return
    G, R = E["gagnant"], E["methodes"]
    xs = sorted(G, key=int)
    noms = list(G[xs[0]])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.3))
    bottom = np.zeros(len(xs))
    for k in noms:
        v = np.array([100 * G[x][k] for x in xs])
        ax1.bar(range(len(xs)), v, bottom=bottom, color=METH.get(k, (k, GRIS))[1], label=METH.get(k, (k,))[0],
                width=0.7, edgecolor="white", lw=1)
        bottom += v
    ax1.set_xticks(range(len(xs)), xs)
    ax1.set(xlabel="taille du jeu n", ylabel="% des jeux", ylim=(0, 100),
            title="Réseau retenu par le portefeuille (plus petit regret)")
    ax1.legend(fontsize=7.5, loc="lower left")
    w = 0.38
    x = np.arange(len(xs))
    a = [R["portefeuille"][s]["eps"] for s in xs]
    b = [R["portefeuille+R"][s]["eps"] for s in xs]
    ax2.bar(x - w / 2, a, w, color=GRIS, label="portefeuille (réseaux seuls)")
    ax2.bar(x + w / 2, b, w, color=C[1], label="+ raffinement au test (C)")
    ax2.set_xticks(x, xs)
    ax2.set(yscale="log", xlabel="taille du jeu n", ylabel="epsilon moyen",
            title="Raffinement au test : descente du regret à partir du réseau")
    ax2.legend(fontsize=8)
    save(fig, os.path.join(FIGURES, "fig12_portefeuille.png"))


def fig13_curriculum(runs_dir):
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ok = False
    for k, col in (("nf_large", C[3]), ("gnn_large", C[4])):
        f = os.path.join(runs_dir, f"{k}.pt")
        if not os.path.exists(f):
            continue
        ck = torch.load(f, map_location="cpu", weights_only=False)
        L = [r for r in ck.get("log", []) if len(r) > 5]
        if not L:
            continue
        L = np.array(L, float)
        a = ck["args"]
        tailles = sorted({a["max_train_size"] + 2, (a["max_train_size"] + a["max_size_curr"]) // 2, a["max_size_curr"]})
        for j, (t, ls) in enumerate(zip(tailles, ("-", "--", ":"))):
            ax.plot(L[:, 0], L[:, 5 + j], color=col, ls=ls, label=f"{METH[k][0].split(' +')[0]} : {t}x{t}")
        ok = True
    if not ok:
        plt.close(fig)
        print("  (pas de journal de curriculum : fig13 ignorée)")
        return
    ax.set(yscale="log", xlabel="pas d'optimisation", ylabel="NashConv (validation, jeux jamais étiquetés)",
           title="Curriculum sans étiquettes : la qualité sur les grands jeux s'améliore pendant l'entraînement")
    ax.legend(fontsize=7.5, ncol=2)
    save(fig, os.path.join(FIGURES, "fig13_curriculum.png"))


def fig14_multi():
    M = _load("multi_equilibres.json")
    if not M:
        return
    T = M["tailles"]
    fig, axes = plt.subplots(1, len(T), figsize=(4.2 * len(T), 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (n, s) in zip(axes, T.items()):
        k = np.arange(1, M["K"] + 1)
        ax.plot(k, 100 * np.array(s["rappel_reseau"]), color=C[6], lw=2.6, label="échantillonneur neuronal (D)")
        ax.plot(k, 100 * np.array(s["rappel_partie1"]), color=C[5], label="partie 1 : regret multi-départs")
        ax.axhline(100 * s["rappel_lemke_howson"], color=C[7], ls="--", lw=1.5, label="Lemke-Howson (m+n étiquettes)")
        if "rappel_union" in s:
            ax.plot(k, 100 * np.array(s["rappel_union"]), color=C[1], ls="-.", label="union réseau + partie 1")
        ax.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
        ax.set(xscale="log", xlabel="nombre d'échantillons K", ylim=(0, 104),
               title=f"{n}x{n} : {s['equilibres_moyen']:.1f} éq. en moyenne ({s['jeux']} jeux)\n"
                     f"temps : réseau {s['temps_reseau_ms']:.0f} ms, partie 1 {s['temps_partie1_ms'] / 1e3:.1f} s")
        ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    axes[0].set_ylabel("% des équilibres du jeu retrouvés (rappel)")
    axes[0].legend(fontsize=7.2, loc="lower right")
    fig.suptitle("Trouver PLUSIEURS équilibres : rappel selon le budget (vérité = énumération complète des supports)",
                 y=1.1)
    save(fig, os.path.join(FIGURES, "fig14_multi_equilibres.png"))


def fig15_exemple_multi():
    M = _load("multi_equilibres.json")
    if not M or not M.get("exemples"):
        return
    ex = M["exemples"][0]
    vrais, res = ex["vrais"], ex["reseau"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for j, (ax, joueur) in enumerate(zip(axes, ("joueur 1 (p)", "joueur 2 (q)"))):
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="#bbbbbb", lw=1)
        for lab, (x, y) in zip(("a1", "a2", "a3"), [(0, 0), (1, 0), (0.5, np.sqrt(3) / 2)]):
            ax.text(x, y, lab, ha="center", va="top" if y == 0 else "bottom", color=TEXTE2, fontsize=8)

        def tern(v):
            v = np.asarray(v)
            return v[1] + 0.5 * v[2], np.sqrt(3) / 2 * v[2]
        for i, e in enumerate(vrais):
            x, y = tern(e[j])
            ax.scatter(x, y, s=260, facecolor="white", edgecolor="#191919", lw=2, zorder=4,
                       label="équilibre exact (énumération)" if i == 0 else None)
        for i, e in enumerate(res):
            x, y = tern(e[j])
            ax.scatter(x, y, s=70, color=C[6], zorder=5, label="trouvé par le réseau" if i == 0 else None)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(joueur)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Jeu 3x3 à {len(vrais)} équilibres : {len(res)} retrouvés par l'échantillonneur neuronal "
                 f"(K = {M['K']} départs aléatoires, tous certifiés)", y=1.0)
    save(fig, os.path.join(FIGURES, "fig15_exemple_multi.png"))


def fig15b_multi_grands():
    """Grands jeux (sans vérité terrain) : nombre d'équilibres distincts certifiés selon la taille."""
    M = _load("multi_equilibres_grands.json")
    if not M:
        return
    T = M["tailles"]
    ns = [int(n) for n in T]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for cle, lab, c in (("eq_reseau", "échantillonneur neuronal", C[6]), ("eq_partie1", "Partie 1 : regret multi-départs", C[5]),
                        ("eq_union", "union", C[1])):
        ax1.plot(ns, [T[str(n)][cle] for n in ns], "o-", color=c, label=lab)
    for cle, lab, c in (("temps_reseau_ms", "réseau", C[6]), ("temps_partie1_ms", "Partie 1", C[5])):
        ax2.plot(ns, [T[str(n)][cle] / 1e3 for n in ns], "o-", color=c, label=lab)
    ax1.set(xscale="log", xlabel="n (jeu n x n)", ylabel="équilibres distincts certifiés",
            title=f"Équilibres trouvés avec K = {M['K']} échantillons")
    ax2.set(xscale="log", yscale="log", xlabel="n (jeu n x n)", ylabel="temps par jeu (s)", title="Temps")
    for ax in (ax1, ax2):
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.legend()
    save(fig, os.path.join(FIGURES, "fig15b_multi_grands_jeux.png"))


def fig16_complexite(device="cpu", tailles=(4, 8, 16, 32, 64, 96), lot=8):
    """B : temps d'une prédiction (T=16) selon la taille, attention axiale vs couches échangeables."""
    import time
    from model import NashFormer, NashGNN
    dev = torch.device(device)
    # même largeur (d = 64) et même profondeur (2 blocs) : seul le type de bloc change
    nets = {"NashFormer (attention axiale)": (NashFormer(d=64, layers=2).to(dev).eval(), C[2]),
            "NashGNN (couches échangeables)": (NashGNN(d=64, layers=2).to(dev).eval(), C[4])}
    res = {k: [] for k in nets}
    for n in tailles:
        A, B = torch.randn(lot, n, n, device=dev), torch.randn(lot, n, n, device=dev)
        for k, (net, _) in nets.items():
            with torch.no_grad():
                net(A, B, iters=2)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t = time.perf_counter()
                net(A, B, iters=16)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
            res[k].append(1e3 * (time.perf_counter() - t) / lot)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, (_, col) in nets.items():
        ax.plot(tailles, res[k], marker="o", color=col, label=k)
    ax.set(xscale="log", yscale="log", xlabel="taille du jeu n (n x n)", ylabel="ms par jeu (T = 16, lot de %d)" % lot,
           title=f"Coût d'une prédiction, à largeur et profondeur égales ({dev.type})")
    ax.set_xticks(list(tailles), [str(t) for t in tailles])
    ax.xaxis.set_minor_formatter(__import__("matplotlib").ticker.NullFormatter())
    ax.legend()
    save(fig, os.path.join(FIGURES, "fig16_complexite.png"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    a = ap.parse_args()
    print("Figures des améliorations A, B, C, D")
    fig11_echelle()
    fig12_portefeuille()
    fig13_curriculum(a.runs)
    fig14_multi()
    fig15_exemple_multi()
    fig16_complexite("cuda" if torch.cuda.is_available() else "cpu")
