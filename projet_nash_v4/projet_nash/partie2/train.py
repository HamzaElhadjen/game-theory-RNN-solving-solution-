"""
train.py - Entraînement des réseaux de la partie 2.

Exemples :
    python train.py --model nashformer --loss hybrid --iters 4 --out runs/nf_hybrid.pt
    python train.py --model nashformer --loss supervised --out runs/nf_sup.pt
    python train.py --model mlp --loss hybrid --out runs/mlp.pt

Pertes (--loss) :
    supervised : set_loss seule (distance au plus proche équilibre connu)
    regret     : nash_conv seule (non supervisée)
    hybrid     : nash_conv + lambda * set_loss  (par défaut)
Les jeux d'un même mini-lot ont la même taille (m, n) : aucun padding n'est
nécessaire pour NashFormer ; la taille change d'un lot à l'autre.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import torch

from games import make_dataset, all_sizes, classic_games, sample_game, FAMILIES
from model import MLPPadded, NashFormer, NashGNN, get_device, n_params, nash_conv, normalize_game, set_loss

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def load_or_make(name, n_games, sizes, seed):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"{name}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    t = time.time()
    data = make_dataset(n_games, sizes, seed=seed)
    if name.startswith("train"):
        # jeux existants à équilibres connus (répétés pour peser dans l'apprentissage)
        for A, B, eqs in classic_games().values():
            data += [(A.astype(np.float32), B.astype(np.float32), eqs, "classic")] * 20
    with open(path, "wb") as f:
        pickle.dump(data, f)
    print(f"[data] {name}: {len(data)} jeux générés en {time.time() - t:.0f}s")
    return data


def group_by_size(data):
    g = defaultdict(list)
    for d in data:
        g[d[0].shape].append(d)
    return g


def to_batch(items, K=8):
    A = torch.tensor(np.stack([d[0] for d in items]))
    B = torch.tensor(np.stack([d[1] for d in items]))
    b, m, n = A.shape
    P = torch.zeros(b, K, m)
    Q = torch.zeros(b, K, n)
    M = torch.zeros(b, K, dtype=torch.bool)
    for i, d in enumerate(items):
        for k, (p, q) in enumerate(d[2][:K]):
            P[i, k], Q[i, k], M[i, k] = torch.tensor(p), torch.tensor(q), True
    return A, B, P, Q, M


def unlabeled_batch(m, n, bs, rng):
    """Jeux SANS étiquette (aucun solveur appelé) : la perte NashConv n'en a pas besoin."""
    games = [sample_game(m, n, FAMILIES[rng.integers(len(FAMILIES))], rng) for _ in range(bs)]
    A = torch.tensor(np.stack([g[0] for g in games]), dtype=torch.float32)
    B = torch.tensor(np.stack([g[1] for g in games]), dtype=torch.float32)
    return A, B


def regret_loss(outs, A, B):
    An, Bn = normalize_game(A, B)
    w = torch.linspace(0.2, 1.0, len(outs), device=A.device)
    w = w / w.sum()
    return sum(w[t] * nash_conv(An, Bn, p, q).mean() for t, (p, q) in enumerate(outs))


def compute_loss(outs, A, B, P, Q, M, loss, lam):
    An, Bn = normalize_game(A, B)        # regret mesuré sur le jeu normalisé (échelle homogène)
    T = len(outs)
    w = torch.linspace(0.2, 1.0, T, device=A.device)      # supervision profonde : poids croissants
    w = w / w.sum()
    tot, last = 0.0, None
    for t, (p, q) in enumerate(outs):
        nc = nash_conv(An, Bn, p, q).mean()
        sl = set_loss(p, q, P, Q, M).mean()
        if loss == "regret":
            l = nc
        elif loss == "supervised":
            l = sl
        else:
            l = nc + lam * sl
        tot = tot + w[t] * l
        last = (nc.item(), sl.item())
    return tot, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nashformer", choices=["nashformer", "gnn", "mlp"])
    ap.add_argument("--loss", default="hybrid", choices=["hybrid", "regret", "supervised"])
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--max_train_size", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--eval_every", type=int, default=250)
    # passage à l'échelle : curriculum sur des jeux NON étiquetés de plus en plus grands
    ap.add_argument("--max_size_curr", type=int, default=0,
                    help="taille max atteinte par le curriculum sans étiquettes (0 = désactivé)")
    ap.add_argument("--p_large", type=float, default=0.5, help="part des lots sans étiquettes")
    ap.add_argument("--tokens", type=int, default=16384, help="budget de cases (m*n*lot) des lots sans étiquettes")
    ap.add_argument("--minutes", type=float, default=1e9, help="budget de temps")
    ap.add_argument("--random_init", type=float, default=0.0,
                    help="part des lots partant de stratégies aléatoires (échantillonneur multi-équilibres)")
    ap.add_argument("--init_scale", type=float, default=3.0, help="écart-type des logits de départ aléatoires")
    ap.add_argument("--init", default=None, help="partir des poids d'un modèle existant (.pt), ex. runs/nf_hybrid.pt")
    ap.add_argument("--pos", action="store_true",
                    help="ablation : ajoute la position des actions (le réseau n'est plus équivariant)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(a.threads)
    dev = get_device(a.device)
    sizes = all_sizes(2, a.max_train_size)
    train = load_or_make(f"train_{a.max_train_size}_{a.n_train}", a.n_train, sizes, seed=1)
    val = load_or_make(f"val_{a.max_train_size}_{min(2000, a.n_train)}", min(2000, a.n_train), sizes, seed=2)
    gtr, gval = group_by_size(train), group_by_size(val)
    keys = sorted(gtr)

    if a.model == "mlp":
        net = MLPPadded(max_size=a.max_train_size)
    elif a.model == "gnn":
        net = NashGNN(d=a.d, layers=a.layers, iters=a.iters)
    else:
        net = NashFormer(d=a.d, layers=a.layers, iters=a.iters, pos=a.pos)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["state"])
        print(f"[model] poids initiaux : {a.init}")
    net = net.to(dev)
    print(f"[model] {a.model} {n_params(net)} paramètres, perte={a.loss}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)

    curr = a.max_size_curr > a.max_train_size and a.model != "mlp"
    val_large = []
    if curr:
        vr = np.random.default_rng(3)
        for s in sorted({a.max_train_size + 2, (a.max_train_size + a.max_size_curr) // 2, a.max_size_curr}):
            val_large.append(unlabeled_batch(s, s, int(np.clip(2 * a.tokens // (s * s), 8, 64)), vr))  # lot borné (mémoire GPU)
        print(f"[curriculum] jeux sans étiquettes jusqu'à {a.max_size_curr}x{a.max_size_curr}, "
              f"validation grandes tailles : {[v[0].shape[1] for v in val_large]}")
    t0, log = time.time(), []
    n_oom = 0
    nc = sl = float("nan")
    for step in range(1, a.steps + 1):
        net.train()
        try:
            if curr and rng.random() < a.p_large:
                # lot SANS étiquettes : taille max courante croissante jusqu'à max_size_curr (70 % des pas)
                cur = int(round(a.max_train_size + (a.max_size_curr - a.max_train_size) * min(1.0, step / (0.7 * a.steps))))
                m, n = rng.integers(2, cur + 1, size=2)
                bs = int(np.clip(a.tokens // (m * n), 4, a.batch))
                A, B = (x.to(dev) for x in unlabeled_batch(m, n, bs, rng))
                loss = regret_loss(net(A, B), A, B)
            else:
                # lot étiqueté (tailles 2..max_train_size) ; taille tirée proportionnellement au nombre de cases
                pr = np.array([k[0] * k[1] for k in keys], float)
                key = keys[rng.choice(len(keys), p=pr / pr.sum())]
                pool = gtr[key]
                idx = rng.integers(len(pool), size=a.batch)
                A, B, P, Q, M = to_batch([pool[i] for i in idx])
                # augmentation : permutation aléatoire des actions (utile pour le MLP)
                pr_, pc_ = torch.randperm(A.shape[1]), torch.randperm(A.shape[2])
                A, B, P, Q = A[:, pr_][:, :, pc_], B[:, pr_][:, :, pc_], P[:, :, pr_], Q[:, :, pc_]
                A, B, P, Q, M = (x.to(dev, non_blocking=True) for x in (A, B, P, Q, M))
                init = None
                if a.random_init > 0 and a.model != "mlp" and rng.random() < a.random_init:
                    b_, m_, n_ = A.shape
                    init = (a.init_scale * torch.randn(b_, m_, device=dev), a.init_scale * torch.randn(b_, n_, device=dev))
                outs = net(A, B, init=init) if init is not None else net(A, B)
                loss, (nc, sl) = compute_loss(outs, A, B, P, Q, M, a.loss, a.lam)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        except torch.cuda.OutOfMemoryError:
            # mémoire GPU insuffisante pour ce lot (grands jeux du curriculum) : on saute le lot au lieu de tout arrêter
            loss = outs = A = B = None
            opt.zero_grad()
            torch.cuda.empty_cache()
            n_oom += 1
            if n_oom in (1, 10, 100):
                print(f"[train] lot trop gros pour la mémoire GPU ({n_oom} lot(s) sauté(s)) : "
                      "réduire --tokens ou --max_size_curr si cela se répète", flush=True)
            sched.step()
            continue
        if step % a.eval_every == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                vs = []
                for k, items in gval.items():
                    A, B, P, Q, M = (x.to(dev) for x in to_batch(items))
                    p, q = net(A, B)[-1]
                    An, Bn = normalize_game(A, B)
                    vs.append((nash_conv(An, Bn, p, q).sum().item(), len(items)))
                vnc = sum(v for v, _ in vs) / sum(n for _, n in vs)
                vl = []
                for A, B in val_large:
                    A, B = A.to(dev), B.to(dev)
                    p, q = net(A, B)[-1]
                    An, Bn = normalize_game(A, B)
                    vl.append(nash_conv(An, Bn, p, q).mean().item())
            el = time.time() - t0
            extra = " | grandes tailles " + " ".join(f"{v:.4f}" for v in vl) if vl else ""
            print(f"step {step:5d} | train nashconv {nc:.4f} set {sl:.4f} | val nashconv {vnc:.4f}{extra} | {el / 60:.1f} min",
                  flush=True)
            log.append((step, nc, sl, vnc, el, *vl))
            if el / 60 > a.minutes:
                print("[train] budget de temps atteint")
                break
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    net = net.cpu()  # modèle sauvegardé sur CPU : rechargeable avec ou sans GPU
    torch.save({"state": net.state_dict(), "args": vars(a), "log": log, "device": str(dev)}, a.out)
    print(f"[train] modèle sauvegardé : {a.out}")


if __name__ == "__main__":
    main()
