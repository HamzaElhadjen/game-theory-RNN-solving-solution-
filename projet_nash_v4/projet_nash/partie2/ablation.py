"""
ablation.py - partie 2.2 : ÉTUDE D'ABLATION. Que rapporte chaque composant ?

Principe : on part de la méthode complète et on RETIRE un composant à la fois, tout le
reste identique (mêmes données, même nombre de pas, même machine). Si la performance
chute, le composant est utile ; sinon il ne l'est pas. Pour savoir si un écart est
significatif, le modèle complet est entraîné avec 3 graines aléatoires : l'écart entre
graines mesure le « bruit » de l'entraînement.

A. Ablations À L'ENTRAÎNEMENT (un modèle ré-entraîné par variante, dossier runs_ablation/)
   complet            NashFormer, perte hybride, raffinement T = 4, équivariant (= nf_hybrid)
   sans_equivariance  + encodage de la POSITION des actions : plus équivariant par construction
                      (il doit l'apprendre par augmentation de données)
   sans_attention     attention axiale remplacée par des couches échangeables (NashGNN de même taille)
   sans_raffinement   une seule passe (T = 1)
   regret_seul        perte NashConv seule (sans les équilibres connus)
   supervise_seul     perte supervisée seule (sans le regret)
B. Ablations AU TEST (modèle complet, sans ré-entraînement)
   nombre d'itérations T au test ; niveau de certification (aucune / supports top-k / + L-BFGS)
C. Composants de la partie 2 (portefeuille, raffinement, certification) : repris de
   resultats/donnees/echelle.json (evaluate_scaling.py) s'il existe.

Mesures : epsilon moyen du réseau seul, % d'équilibres exacts après certification,
erreur d'équivariance (écart de prédiction quand on permute les actions du jeu).

Usage :
    python ablation.py --entrainer            # entraîne les variantes manquantes (GPU : ~30-40 min) puis évalue
    python ablation.py                        # évalue seulement (modèles déjà dans runs_ablation/)
    python ablation.py --rapide --entrainer   # test de bon fonctionnement (quelques minutes)
Sortie : resultats/donnees/ablation.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

import evaluate as ev
from certify import certify, certify_plus
from model import get_device

HERE = os.path.dirname(os.path.abspath(__file__))
from chemins import DONNEES as RES, FIGURES  # noqa: E402

BASE = ["--model", "nashformer", "--loss", "hybrid", "--iters", "4"]
VARIANTES = {
    "complet_s0": (BASE + ["--seed", "0"], "méthode complète (graine 0)"),
    "complet_s1": (BASE + ["--seed", "1"], "méthode complète (graine 1)"),
    "complet_s2": (BASE + ["--seed", "2"], "méthode complète (graine 2)"),
    "sans_equivariance": (BASE + ["--pos"], "position des actions encodée : plus équivariant"),
    "sans_attention": (["--model", "gnn", "--loss", "hybrid", "--iters", "4", "--d", "64", "--layers", "2"],
                       "couches échangeables au lieu de l'attention axiale"),
    "sans_raffinement": (["--model", "nashformer", "--loss", "hybrid", "--iters", "1"], "une seule passe (T = 1)"),
    "regret_seul": (["--model", "nashformer", "--loss", "regret", "--iters", "4"], "perte NashConv seule"),
    "supervise_seul": (["--model", "nashformer", "--loss", "supervised", "--iters", "4"], "perte supervisée seule"),
}


# variantes dont la recette est EXACTEMENT celle d'un modèle de la partie 2 (même données, graine 0,
# 4000 pas) : on réutilise ce modèle au lieu de le ré-entraîner (gain : 4 entraînements sur 8)
REUTILISE = {"complet_s0": "nf_hybrid", "sans_raffinement": "nf_oneshot", "regret_seul": "nf_regret",
             "supervise_seul": "nf_sup"}


def entrainer(runs, steps, device, rapide, source):
    os.makedirs(runs, exist_ok=True)
    for nom, src in REUTILISE.items():
        src, dst = os.path.join(source, f"{src}.pt"), os.path.join(runs, f"{nom}.pt")
        if rapide or os.path.exists(dst) or not os.path.exists(src):
            continue
        if torch.load(src, map_location="cpu", weights_only=False)["args"].get("steps") == steps:
            shutil.copy(src, dst)
            print(f"[ablation] {nom} <- {os.path.relpath(src, HERE)} (même recette, déjà entraîné)")
    for nom, (opts, _) in VARIANTES.items():
        out = os.path.join(runs, f"{nom}.pt")
        if os.path.exists(out):
            print(f"[ablation] {nom} : déjà entraîné ({out})")
            continue
        extra = ["--steps", "60", "--n_train", "1500", "--eval_every", "30"] if rapide else ["--steps", str(steps)]
        cmd = [sys.executable, "train.py", *opts, *extra, "--device", device, "--out", out]
        print(f"\n[ablation] entraînement {nom} : {' '.join(cmd[2:])}", flush=True)
        t = time.time()
        subprocess.run(cmd, cwd=HERE, check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        print(f"[ablation] {nom} entraîné en {(time.time() - t) / 60:.1f} min", flush=True)


def _T(net):
    """T au test : 16 pour les modèles itératifs, 1 pour le modèle à une passe."""
    return 1 if getattr(net, "iters", 4) == 1 else 16


def erreur_equivariance(net, n_jeux=50, taille=8, seed=0):
    """Moyenne de max|p(jeu permuté) - permutation(p(jeu))| : 0 pour un réseau équivariant."""
    rng = np.random.default_rng(seed)
    G = ev.random_games(n_jeux, taille, taille, seed=seed + 77)
    P, _ = ev.predict(net, G, _T(net))
    errs = []
    for (A, B), (p, q) in zip(G, P):
        pr, pc = rng.permutation(taille), rng.permutation(taille)
        [(p2, q2)], _ = ev.predict(net, [(A[pr][:, pc], B[pr][:, pc])], _T(net))
        errs.append(max(np.abs(p2 - p[pr]).max(), np.abs(q2 - q[pc]).max()))
    return float(np.mean(errs))


def evaluer_variante(net, jeux_par_taille):
    r = {}
    for s, G in jeux_par_taille.items():
        P, dt = ev.predict(net, G, _T(net))
        e = [ev.eps(A, B, *pq) for (A, B), pq in zip(G, P)]
        t0 = time.perf_counter()
        C = [certify_plus(A, B, *pq) for (A, B), pq in zip(G, P)]
        tc = (time.perf_counter() - t0) / len(G)
        ec = [ev.eps(A, B, c[0], c[1]) for (A, B), c in zip(G, C)]
        r[str(s)] = {"eps": float(np.mean(e)), "exact_certifie": float(np.mean(np.array(ec) < 1e-6)),
                     "certifie_etape1": float(np.mean([c[3] and c[4] == 1 for c in C])),
                     "temps_ms": 1e3 * (dt + tc)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrainer", action="store_true")
    ap.add_argument("--steps", type=int, default=4000, help="pas d'entraînement par variante (4000 = nf_hybrid)")
    ap.add_argument("--runs", default=os.path.join(HERE, "runs_ablation"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n", type=int, default=150, help="jeux de test par taille")
    ap.add_argument("--tailles", default="2,4,8,16,32,64,100")
    ap.add_argument("--n_grand", type=int, default=30, help="jeux de test par taille pour n >= 32 (certification plus lente)")
    ap.add_argument("--source", default=os.path.join(HERE, "runs"), help="dossier des modèles déjà entraînés réutilisables")
    ap.add_argument("--rapide", action="store_true")
    a = ap.parse_args()
    if a.rapide:
        a.n, a.n_grand, a.tailles, a.steps = 8, 3, "2,8,32,100", 60
        if a.runs == os.path.join(HERE, "runs_ablation"):
            a.runs = os.path.join(HERE, "runs_ablation_rapide")
    dev = get_device(a.device)
    ev.DEV = dev
    if a.entrainer:
        entrainer(a.runs, a.steps, a.device, a.rapide, a.source)
    tailles = [int(s) for s in a.tailles.split(",")]
    # mêmes jeux de test pour toutes les variantes (distribution d'entraînement ; 12 et 24 : hors tailles vues)
    jeux = {s: [(A.astype(np.float64), B.astype(np.float64))
                for A, B in ev.random_games(a.n if s < 32 else a.n_grand, s, s, seed=9000 + s)]
            for s in tailles}
    out = {"config": {"n": a.n, "n_grand": a.n_grand, "tailles": tailles, "device": str(dev), "steps": a.steps,
                      "descriptions": {k: v[1] for k, v in VARIANTES.items()}},
           "variantes": {}}
    t_start = time.time()
    for nom in VARIANTES:
        path = os.path.join(a.runs, f"{nom}.pt")
        if not os.path.exists(path):
            print(f"[ablation] {nom} absent ({path}) : lancer avec --entrainer")
            continue
        net = ev.load(path)
        r = {"par_taille": evaluer_variante(net, jeux), "equivariance": erreur_equivariance(net)}
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("log"):
            r["val_nashconv_final"] = float(ck["log"][-1][3])
        out["variantes"][nom] = r
        print(f"[ablation] {nom:18s} " + " | ".join(
            f"{s}: eps {v['eps']:.4f} exact {v['exact_certifie']:.0%}" for s, v in r["par_taille"].items())
              + f" | équiv. {r['equivariance']:.1e}", flush=True)

    # bruit d'entraînement : moyenne et écart-type des 3 graines du modèle complet
    seeds = [out["variantes"][k] for k in ("complet_s0", "complet_s1", "complet_s2") if k in out["variantes"]]
    if seeds:
        out["complet_moyenne"] = {s: {m: [float(np.mean([v["par_taille"][s][m] for v in seeds])),
                                          float(np.std([v["par_taille"][s][m] for v in seeds]))]
                                      for m in ("eps", "exact_certifie")} for s in map(str, tailles)}

    # B. ablations au test sur le modèle complet
    ref = next((os.path.join(a.runs, f"{k}.pt") for k in ("complet_s0", "complet_s1")
                if os.path.exists(os.path.join(a.runs, f"{k}.pt"))), None)
    if ref:
        net = ev.load(ref)
        Ts = [1, 2, 4, 8, 16, 32]
        out["iterations_test"] = {"T": Ts, "eps": {}}
        for s in tailles:
            G = jeux[s]
            out["iterations_test"]["eps"][str(s)] = [
                float(np.mean([ev.eps(A, B, *pq) for (A, B), pq in zip(G, ev.predict(net, G, T)[0])])) for T in Ts]
        cert = {}
        for s in tailles:
            G = jeux[s]
            P, _ = ev.predict(net, G, 16)
            c1 = [certify(A, B, *pq) for (A, B), pq in zip(G, P)]
            c2 = [certify_plus(A, B, *pq) for (A, B), pq in zip(G, P)]
            cert[str(s)] = {"aucune": float(np.mean([ev.eps(A, B, *pq) < 1e-6 for (A, B), pq in zip(G, P)])),
                            "supports_topk": float(np.mean([c[3] for c in c1])),
                            "topk_plus_lbfgs": float(np.mean([ev.eps(A, B, c[0], c[1]) < 1e-6
                                                              for (A, B), c in zip(G, c2)]))}
        out["certification"] = cert
        print("[ablation] certification :", cert)

    # C. composants de la partie 2 (si le banc d'essai d'échelle a été lancé)
    ech = os.path.join(RES, "echelle.json")
    if os.path.exists(ech):
        with open(ech, encoding="utf-8") as fh:
            E = json.load(fh)["methodes"]
        cles = ["nf_large", "gnn_large", "portefeuille", "portefeuille+R", "NashNet-C"]
        out["partie3"] = {k: {n: E[k][n]["exact"] for n in E[k]} for k in cles if k in E}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "ablation.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print(f"[ablation] -> {os.path.join(RES, 'ablation.json')}  ({(time.time() - t_start) / 60:.1f} min d'évaluation)")


if __name__ == "__main__":
    main()
