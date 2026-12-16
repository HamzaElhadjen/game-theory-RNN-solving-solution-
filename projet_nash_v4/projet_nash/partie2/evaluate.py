"""
evaluate.py - Benchmarks de la partie 2  ->  resultats/donnees/benchmark.json

Métrique : epsilon = regret maximal max(r1, r2) sur le jeu dont les gains de
chaque joueur sont ramenés dans [0, 1] (epsilon-équilibre de Nash relatif).

Mesures (toutes reprises par figures.py) :
    par_taille       epsilon moyen, % résolus (1e-2 et 1e-6), temps/jeu, par méthode et taille n x n
    raffinement      epsilon du modèle final selon le nombre d'itérations T au test
    rectangulaires   jeux m x n hors entraînement
    grille           carte (m, n) ∈ [2..12]² : epsilon du réseau et % certifiés
    calibration      probabilités prédites vs probabilités de l'équilibre exact
    exemple          un jeu 8x8 détaillé (prédiction vs équilibre certifié)
    classiques       9 jeux célèbres à équilibres connus

Usage :
    python evaluate.py                 # complet (200 jeux par taille, 2..12)
    python evaluate.py --rapide        # test rapide (quelques minutes sur CPU)
    python evaluate.py --n 100 --device cuda
"""
from __future__ import annotations

import argparse
import json
import os
import time
from math import comb

import numpy as np
import torch

from games import make_dataset, classic_games, sample_game, FAMILIES
from model import NashFormer, build_model, get_device
from certify import certify, certify_plus
from nash_solver import lemke_howson, regret_minimization

HERE = os.path.dirname(os.path.abspath(__file__))
from chemins import DONNEES as RES, FIGURES  # noqa: E402
DEV = torch.device("cpu")


def eps(A, B, p, q):
    A = (A - A.min()) / max(np.ptp(A), 1e-12)
    B = (B - B.min()) / max(np.ptp(B), 1e-12)
    r1 = (A @ q).max() - p @ A @ q
    r2 = (B.T @ p).max() - p @ B @ q
    return float(max(r1, r2))


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_model(ck["args"])
    net.load_state_dict(ck["state"])
    return net.to(DEV).eval()


def _sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def predict(net, games, iters=None):
    """Prédiction par lot (jeux de même taille) ; renvoie [(p, q)] et le temps moyen par jeu."""
    A = torch.tensor(np.stack([g[0] for g in games]), dtype=torch.float32, device=DEV)
    B = torch.tensor(np.stack([g[1] for g in games]), dtype=torch.float32, device=DEV)
    _sync()
    t = time.perf_counter()
    with torch.no_grad():
        kw = {"iters": iters} if isinstance(net, NashFormer) else {}
        p, q = net(A, B, **kw)[-1]
    _sync()
    dt = (time.perf_counter() - t) / len(games)
    p, q = p.double().cpu().numpy(), q.double().cpu().numpy()
    return [(p[i], q[i]) for i in range(len(games))], dt


def random_games(n_games, m, n, seed):
    """Jeux sans étiquette (pour les mesures qui n'en ont pas besoin)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_games):
        A, B = sample_game(m, n, FAMILIES[rng.integers(len(FAMILIES))], rng)
        out.append((A.astype(np.float32), B.astype(np.float32)))
    return out


def main():
    global DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="jeux de test par taille")
    ap.add_argument("--max_size", type=int, default=12)
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"), help="dossier des modèles .pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rapide", action="store_true", help="petite configuration de test")
    a = ap.parse_args()
    if a.rapide:
        a.n, a.max_size = 20, 8
    DEV = get_device(a.device)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    sizes = range(2, a.max_size + 1)
    n_ref = max(5, min(50, a.n // 4))           # sous-échantillon pour les solveurs de référence (lents)

    names = ["mlp", "nf_oneshot", "nf_sup", "nf_regret", "nf_hybrid"]
    nets = {k: load(os.path.join(a.runs, f"{k}.pt")) for k in names if os.path.exists(os.path.join(a.runs, f"{k}.pt"))}
    print("[eval] modèles :", ", ".join(nets) or "aucun")
    final = nets.get("nf_hybrid") or next((v for k, v in nets.items() if k != "mlp"), None)

    t_start = time.time()
    test = {n: make_dataset(a.n, [(n, n)], seed=1000 + n) for n in sizes}
    print(f"[eval] jeux de test générés en {time.time() - t_start:.0f}s")
    res, essais, calib = {}, {}, []

    def record(method, n, e, dt, extra=None):
        d = res.setdefault(method, {})
        d[n] = {"eps": float(np.mean(e)), "eps_median": float(np.median(e)),
                "solved@1e-2": float(np.mean(np.array(e) < 1e-2)),
                "solved@1e-6": float(np.mean(np.array(e) < 1e-6)), "time_ms": 1e3 * dt}
        if extra:
            d[n].update(extra)

    for n, games in test.items():
        print(f"--- taille {n}x{n} ---", flush=True)
        record("uniforme", n, [eps(A, B, np.ones(n) / n, np.ones(n) / n) for A, B, *_ in games], 0.0)
        for name, net in nets.items():
            if name == "mlp" and n > net.N:
                continue
            iters_list = [None] if name in ("mlp", "nf_oneshot") else [None, 16]
            for it in iters_list:
                predict(net, games[:2], it)  # échauffement (GPU)
                preds, dt = predict(net, games, it)
                label = name if it is None else f"{name}_T{it}"
                record(label, n, [eps(g[0], g[1], *pq) for g, pq in zip(games, preds)], dt)
                if name in ("nf_hybrid", "nf_regret") and it == 16:
                    # réseau + certification exacte par supports (partie 1)
                    for tag, fn in (("certif", certify), ("certif+", certify_plus)):
                        e, tries, ok, t0 = [], [], [], time.perf_counter()
                        for g, (p, q) in zip(games, preds):
                            out = fn(g[0], g[1], p, q)
                            e.append(eps(g[0], g[1], out[0], out[1]))
                            tries.append(out[2])
                            ok.append(out[3])
                            if name == "nf_hybrid" and tag == "certif+" and out[3] and len(calib) < 6000:
                                calib += [(float(x), float(y), n) for x, y in zip(np.r_[p, q], np.r_[out[0], out[1]])]
                        dtc = (time.perf_counter() - t0) / len(games) + dt
                        record(f"{name}_T16+{tag}", n, e, dtc,
                               {"supports_essayes": float(np.mean(tries)), "certifies": float(np.mean(ok)),
                                "supports_enum_total": comb(2 * n, n) - 1})
                        if name == "nf_hybrid" and tag == "certif":
                            essais[n] = [int(x) for x in tries]
        # références « solveurs » (partie 1)
        sub = games[:n_ref]
        t0 = time.perf_counter()
        e = [eps(A, B, *lemke_howson(A, B, 0)) for A, B, *_ in sub]
        record("lemke_howson", n, e, (time.perf_counter() - t0) / len(sub))
        sub = games[:max(5, n_ref // 2)]
        t0 = time.perf_counter()
        e = [eps(A, B, *regret_minimization(A, B, n_starts=10)) for A, B, *_ in sub]
        record("partie1_regret_min", n, e, (time.perf_counter() - t0) / len(sub))
        for k, v in res.items():
            if n in v:
                print(f"  {k:24s} eps={v[n]['eps']:.4f} ok@1e-6={v[n]['solved@1e-6']:.2f} "
                      f"t={v[n]['time_ms']:.2f}ms", flush=True)

    out = {"config": {"n_par_taille": a.n, "tailles": list(sizes), "device": str(DEV),
                      "modeles": list(nets)},
           "par_taille": {k: {str(n): v for n, v in d.items()} for k, d in res.items()},
           "supports_essayes": {str(k): v for k, v in essais.items()},
           "calibration": calib}

    if final is not None:
        # raffinement itératif : epsilon selon T (poids partagés -> T libre au test)
        Ts = [1, 2, 4, 8, 16, 32]
        ref_sizes = [n for n in (3, 6, 9, 12) if n <= a.max_size]
        out["raffinement"] = {"T": Ts, "eps": {}}
        for n in ref_sizes:
            g = test[n]
            out["raffinement"]["eps"][str(n)] = [
                float(np.mean([eps(x[0], x[1], *pq) for x, pq in zip(g, predict(final, g, T)[0])])) for T in Ts]
        print("[eval] raffinement :", out["raffinement"]["eps"])

        # jeux rectangulaires hors entraînement
        rect = {}
        pairs = [(2, 10), (10, 2), (4, 12), (12, 4), (8, 12), (12, 8)]
        if a.rapide:
            pairs = [(2, 8), (8, 2), (3, 7)]
        for (m, n) in pairs:
            games = make_dataset(max(20, a.n // 2), [(m, n)], seed=7 * m + n)
            preds, dt = predict(final, games, 16)
            outs = [certify_plus(g[0], g[1], *pq) for g, pq in zip(games, preds)]
            rect[f"{m}x{n}"] = {
                "uniforme": float(np.mean([eps(g[0], g[1], np.ones(m) / m, np.ones(n) / n) for g in games])),
                "reseau": float(np.mean([eps(g[0], g[1], *pq) for g, pq in zip(games, preds)])),
                "reseau+certif+": float(np.mean([eps(g[0], g[1], o[0], o[1]) for g, o in zip(games, outs)])),
                "certifies": float(np.mean([o[3] for o in outs]))}
            print(f"  {m}x{n}", rect[f"{m}x{n}"], flush=True)
        out["rectangulaires"] = rect

        # carte de généralisation (m, n) : epsilon du réseau seul et % certifiés
        lo, hi = 2, a.max_size
        k = 10 if a.rapide else 40
        E = np.zeros((hi - lo + 1, hi - lo + 1))
        Cc = np.zeros_like(E)
        for m in range(lo, hi + 1):
            for n in range(lo, hi + 1):
                games = random_games(k, m, n, seed=100 * m + n)
                preds, _ = predict(final, games, 16)
                E[m - lo, n - lo] = np.mean([eps(g[0], g[1], *pq) for g, pq in zip(games, preds)])
                Cc[m - lo, n - lo] = np.mean([certify(g[0], g[1], *pq)[3] for g, pq in zip(games, preds)])
        out["grille"] = {"tailles": list(range(lo, hi + 1)), "eps": E.tolist(), "certifies": Cc.tolist(),
                         "jeux_par_case": k}
        print("[eval] grille (m, n) terminée", flush=True)

        # exemple détaillé (8x8 si possible)
        # on choisit un jeu dont l'équilibre trouvé est bien MIXTE (support >= 3) : plus parlant
        ne = min(8, a.max_size)
        for seed in range(2026, 2226):
            g = random_games(1, ne, ne, seed=seed)[0]
            [(p, q)], _ = predict(final, [g], 16)
            p2, q2, _, ok, _ = certify_plus(g[0], g[1], p, q)
            if ok and (np.asarray(p2) > 1e-9).sum() >= min(3, ne):
                break
        out["exemple"] = {"A": g[0].tolist(), "B": g[1].tolist(), "p": p.tolist(), "q": q.tolist(),
                          "p_exact": np.asarray(p2).tolist(), "q_exact": np.asarray(q2).tolist(),
                          "eps_reseau": eps(g[0], g[1], p, q), "eps_exact": eps(g[0], g[1], p2, q2)}

        # jeux classiques (existants, équilibres connus)
        cl = {}
        for name, (A, B, eqs) in classic_games().items():
            [(p, q)], _ = predict(final, [(A, B)], 16)
            p2, q2, k_, ok, _ = certify_plus(A, B, p, q)
            cl[name] = {"p": np.round(p, 3).tolist(), "q": np.round(q, 3).tolist(),
                        "eps": eps(A, B, p, q), "certifie": bool(ok),
                        "p_cert": np.round(p2, 3).tolist(), "q_cert": np.round(q2, 3).tolist(),
                        "eqs_connus": [[np.round(x, 3).tolist(), np.round(y, 3).tolist()] for x, y in eqs]}
        out["classiques"] = cl

    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, "benchmark.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"[eval] résultats -> {os.path.abspath(path)}  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
