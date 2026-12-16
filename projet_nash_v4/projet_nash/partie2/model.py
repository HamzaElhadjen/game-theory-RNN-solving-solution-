"""
model.py - partie 2 : réseaux prédisant un équilibre de Nash mixte.

Notations : jeu (A, B) de taille m x n, sorties p ∈ Δ_m, q ∈ Δ_n.

Modèles
-------
* MLPPadded        : référence « naïve ». Matrices complétées par du padding
                     (zéros) jusqu'à une taille maximale fixe + masque, MLP,
                     softmax masqué. Ne peut PAS traiter de jeu plus grand que
                     la taille de padding.
* NashFormer       : notre modèle. Chaque cellule (i, j) est un « token »
  (contribution)     portant (A_ij, B_ij). Les blocs alternent une attention sur
                     la ligne i (sur les j) et une attention sur la colonne j
                     (sur les i) (attention axiale, cf. NfgTransformer, Liu et al.
                     ICLR 2024). Le réseau est donc :
                       - équivariant aux permutations des actions de chaque joueur,
                       - indépendant de la taille (aucun paramètre ne dépend de m, n),
                       - équivariant à l'échange des joueurs PAR CONSTRUCTION
                         (même réseau appliqué aux vues (A,B) et (B^T,A^T)),
                       - invariant aux transformations affines positives des gains
                         (normalisation qui ne modifie pas les équilibres).
                     + RAFFINEMENT ITÉRATIF À POIDS PARTAGÉS : à chaque itération
                     t, le réseau reçoit la stratégie courante (p_t, q_t) et les
                     quantités de « meilleure réponse » (Aq_t, B^T p_t, regrets
                     par action), et corrige ses logits. Comme les poids sont
                     partagés, on peut faire PLUS d'itérations au test qu'à
                     l'entraînement (calcul adaptatif, utile pour les grands jeux).

Pertes
------
* nash_conv        : somme des regrets r1 + r2 (« exploitabilité »), nulle ssi
                     (p, q) est un équilibre de Nash. Non supervisée : ne dépend
                     pas de l'équilibre cible, donc ne pénalise pas un équilibre
                     valide différent de celui de l'étiquette.
* set_loss         : distance au PLUS PROCHE des équilibres connus du jeu
                     (min sur l'ensemble des étiquettes) : supervision qui
                     respecte la multiplicité des équilibres.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Prétraitement invariant (n'altère pas l'ensemble des équilibres de Nash)
# --------------------------------------------------------------------------- #
def normalize_game(A, B, eps=1e-8):
    """
    A, B : (batch, m, n).
    - joueur 1 : retirer à A la moyenne de chaque COLONNE ne change pas ses
      meilleures réponses (ajoute une constante à tous ses gains face à q) ;
    - joueur 2 : retirer à B la moyenne de chaque LIGNE ;
    - puis division par l'écart-type (transformation affine positive).
    """
    A = A - A.mean(dim=1, keepdim=True)
    B = B - B.mean(dim=2, keepdim=True)
    A = A / (A.flatten(1).std(dim=1).view(-1, 1, 1) + eps)
    B = B / (B.flatten(1).std(dim=1).view(-1, 1, 1) + eps)
    return A, B


# --------------------------------------------------------------------------- #
# Pertes
# --------------------------------------------------------------------------- #
def regrets(A, B, p, q):
    """Regrets r1, r2 (batch,) : gain d'une déviation vers la meilleure stratégie pure."""
    Aq = torch.einsum("bij,bj->bi", A, q)
    BTp = torch.einsum("bij,bi->bj", B, p)
    v1 = (p * Aq).sum(-1)
    v2 = (q * BTp).sum(-1)
    return Aq.max(-1).values - v1, BTp.max(-1).values - v2


def nash_conv(A, B, p, q):
    r1, r2 = regrets(A, B, p, q)
    return r1 + r2


def set_loss(p, q, P_star, Q_star, mask_eq):
    """
    P_star (batch, K, m), Q_star (batch, K, n), mask_eq (batch, K) : K équilibres
    connus par jeu (padding). Renvoie min_k ||p - p*_k||^2 + ||q - q*_k||^2.
    """
    d = ((p[:, None] - P_star) ** 2).sum(-1) + ((q[:, None] - Q_star) ** 2).sum(-1)
    d = d.masked_fill(~mask_eq, float("inf"))
    return d.min(dim=1).values


# --------------------------------------------------------------------------- #
# Référence : MLP sur matrices complétées (padding) + softmax masqué
# --------------------------------------------------------------------------- #
class MLPPadded(nn.Module):
    def __init__(self, max_size=6, hidden=512, depth=4):
        super().__init__()
        self.N = max_size
        layers, d_in = [], 3 * max_size * max_size
        for _ in range(depth):
            layers += [nn.Linear(d_in, hidden), nn.GELU()]
            d_in = hidden
        layers.append(nn.Linear(hidden, 2 * max_size))
        self.net = nn.Sequential(*layers)

    def forward(self, A, B, **_):
        b, m, n = A.shape
        N = self.N
        if m > N or n > N:
            raise ValueError(f"MLPPadded ne traite que des jeux <= {N}x{N}")
        A, B = normalize_game(A, B)
        X = torch.zeros(b, 3, N, N, device=A.device)
        X[:, 0, :m, :n], X[:, 1, :m, :n], X[:, 2, :m, :n] = A, B, 1.0  # canal 2 = masque
        out = self.net(X.flatten(1))
        lp, lq = out[:, :N], out[:, N:]
        neg = torch.finfo(out.dtype).min
        lp = lp.masked_fill(torch.arange(N, device=A.device) >= m, neg)
        lq = lq.masked_fill(torch.arange(N, device=A.device) >= n, neg)
        p = F.softmax(lp, -1)[:, :m]
        q = F.softmax(lq, -1)[:, :n]
        return [(p, q)]


# --------------------------------------------------------------------------- #
# NashFormer : attention axiale équivariante + raffinement itératif
# --------------------------------------------------------------------------- #
class AxialBlock(nn.Module):
    """Attention sur les lignes, puis sur les colonnes, puis MLP (pré-normalisation)."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.att_row = nn.MultiheadAttention(d, heads, batch_first=True)
        self.att_col = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h):  # h : (b, m, n, d)
        b, m, n, d = h.shape
        x = self.n1(h).reshape(b * m, n, d)                       # tokens d'une même ligne
        h = h + self.att_row(x, x, x, need_weights=False)[0].reshape(b, m, n, d)
        x = self.n2(h).transpose(1, 2).reshape(b * n, m, d)       # tokens d'une même colonne
        h = h + self.att_col(x, x, x, need_weights=False)[0].reshape(b, n, m, d).transpose(1, 2)
        return h + self.mlp(self.n3(h))


class ExchangeableBlock(nn.Module):
    """
    Couche « échangeable » sur le graphe biparti actions-lignes / actions-colonnes
    (cf. Hartford et al., NeurIPS 2016 ; Hartford et al., ICML 2018).
    Chaque arête (i, j) porte un état h_ij ; on agrège sur sa ligne et sa colonne
    (moyenne et maximum) et sur tout le jeu, puis un MLP met à jour l'arête.
    Coût O(m n d) au lieu de O(m n (m + n) d) pour l'attention axiale :
    beaucoup mieux adapté aux GRANDS jeux.
    """

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(7 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h):  # h : (b, m, n, d)
        x = self.norm(h)
        b, m, n, d = x.shape
        row_mean, row_max = x.mean(2, keepdim=True), x.max(2, keepdim=True).values   # (b, m, 1, d)
        col_mean, col_max = x.mean(1, keepdim=True), x.max(1, keepdim=True).values   # (b, 1, n, d)
        glob = x.mean((1, 2), keepdim=True)
        z = torch.cat([x, row_mean.expand_as(x), row_max.expand_as(x), col_mean.expand_as(x),
                       col_max.expand_as(x), glob.expand_as(x), x * row_mean], -1)
        return h + self.mlp(z)


class _Core(nn.Module):
    """Réseau d'UNE vue : (A, B) du point de vue du joueur « lignes »."""

    N_STATIC, N_DYN = 2, 8

    def __init__(self, d, layers, heads, kind="axial", pos=False):
        super().__init__()
        self.pos = pos   # ablation « sans équivariance » : on ajoute la POSITION (i, j) de chaque case
        self.emb_static = nn.Linear(self.N_STATIC, d)
        self.emb_dyn = nn.Linear(self.N_DYN, d)
        make = (lambda: AxialBlock(d, heads)) if kind == "axial" else (lambda: ExchangeableBlock(d))
        self.blocks = nn.ModuleList([make() for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, A, B, p, q, h0=None):
        """Renvoie la correction des logits du joueur lignes, (b, m)."""
        Aq = torch.einsum("bij,bj->bi", A, q)
        BTp = torch.einsum("bij,bi->bj", B, p)
        r1 = Aq - (p * Aq).sum(-1, keepdim=True)        # avantage de chaque ligne
        r2 = BTp - (q * BTp).sum(-1, keepdim=True)      # avantage de chaque colonne
        b, m, n = A.shape
        dyn = torch.stack([
            p[:, :, None].expand(b, m, n), q[:, None, :].expand(b, m, n),
            r1[:, :, None].expand(b, m, n), r2[:, None, :].expand(b, m, n),
            A * q[:, None, :], B * p[:, :, None],
            (r1 >= r1.max(-1, keepdim=True).values - 1e-6).float()[:, :, None].expand(b, m, n),
            (r2 >= r2.max(-1, keepdim=True).values - 1e-6).float()[:, None, :].expand(b, m, n),
        ], dim=-1)
        if h0 is None:
            h0 = self.emb_static(torch.stack([A, B], -1))
            if self.pos:
                h0 = h0 + position_encoding(m, n, h0.shape[-1], A.device)[None]
        h = h0 + self.emb_dyn(dyn)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        pooled = torch.cat([h.mean(2), h.max(2).values], -1)   # agrégation sur les colonnes
        return self.head(pooled).squeeze(-1), h0


def position_encoding(m, n, d, device):
    """Encodage sinusoïdal des indices de ligne (d/2 premières dimensions) et de colonne (d/2
    suivantes), défini pour toute taille. Utilisé UNIQUEMENT par l'ablation « sans équivariance » :
    le réseau peut alors distinguer l'action 1 de l'action 2, il n'est plus équivariant aux
    permutations par construction (il doit l'apprendre par augmentation de données)."""
    h = d // 2
    f = torch.exp(-torch.arange(0, h, 2, device=device).float() * (4.0 / h))      # fréquences
    def enc(k):
        x = torch.arange(k, device=device).float()[:, None] * f[None]
        return torch.cat([torch.sin(x), torch.cos(x)], -1)[:, :h]               # (k, h)
    pr, pc = enc(m), enc(n)
    return torch.cat([pr[:, None, :].expand(m, n, h), pc[None, :, :].expand(m, n, h)], -1)


class NashFormer(nn.Module):
    """kind="axial" : NashFormer (attention axiale) ; kind="gnn" : NashGNN (couches échangeables).
    pos=True : variante d'ablation NON équivariante (encodage de position des actions)."""

    def __init__(self, d=64, layers=2, heads=4, iters=4, kind="axial", pos=False):
        super().__init__()
        self.core = _Core(d, layers, heads, kind, pos)
        self.iters = iters
        self.kind = kind

    def forward(self, A, B, iters=None, init=None):
        """
        Renvoie la liste [(p_t, q_t)] des itérations (supervision profonde).
        init : logits de départ (lp0, lq0) ; None = départ uniforme. Un départ ALÉATOIRE
        fait du réseau un échantillonneur d'équilibres (amélioration D) : selon le point
        de départ, la dynamique apprise converge vers des équilibres différents.
        """
        A, B = normalize_game(A, B)
        b, m, n = A.shape
        At, Bt = B.transpose(1, 2), A.transpose(1, 2)            # vue du joueur 2
        if init is None:
            lp = torch.zeros(b, m, device=A.device)
            lq = torch.zeros(b, n, device=A.device)
        else:
            lp, lq = init[0].to(A.device), init[1].to(A.device)
        p, q = F.softmax(lp, -1), F.softmax(lq, -1)              # départ : uniforme
        h1 = h2 = None
        outs = []
        for _ in range(iters or self.iters):
            dp, h1 = self.core(A, B, p, q, h1)
            dq, h2 = self.core(At, Bt, q, p, h2)
            lp, lq = lp + dp, lq + dq                            # correction résiduelle
            p, q = F.softmax(lp, -1), F.softmax(lq, -1)
            outs.append((p, q))
        return outs


def NashGNN(d=96, layers=4, iters=4, **_):
    """Deuxième architecture : même raffinement itératif, blocs échangeables (graphe biparti)."""
    return NashFormer(d=d, layers=layers, iters=iters, kind="gnn")


def build_model(a):
    """Reconstruit un modèle depuis les arguments sauvegardés par train.py (dict)."""
    if a["model"] == "mlp":
        return MLPPadded(a["max_train_size"])
    kind = "gnn" if a["model"] == "gnn" else "axial"
    return NashFormer(a["d"], a["layers"], iters=a["iters"], kind=kind, pos=a.get("pos", False))


# --------------------------------------------------------------------------- #
# Raffinement au test : descente du regret à partir de la prédiction (batch, GPU)
# --------------------------------------------------------------------------- #
def refine_regret(A, B, p, q, steps=200, lr=0.05):
    """
    Minimise f(p, q) = sum_i max(0, (Aq)_i - pAq)^2 + sum_j max(0, (B^T p)_j - pBq)^2
    (la fonction de la partie 1) par Adam sur les logits, en partant de la sortie
    du réseau. Entièrement vectorisé : tout un lot de jeux à la fois sur GPU.
    A, B : (b, m, n) normalisés ; p, q : (b, m), (b, n). Renvoie (p, q).
    """
    with torch.enable_grad():
        lp = torch.log(p.detach().clamp_min(1e-9)).requires_grad_(True)
        lq = torch.log(q.detach().clamp_min(1e-9)).requires_grad_(True)
        opt = torch.optim.Adam([lp, lq], lr=lr)
        best = (torch.full((A.shape[0],), float("inf"), device=A.device), p.detach(), q.detach())
        for _ in range(steps):
            pp, qq = F.softmax(lp, -1), F.softmax(lq, -1)
            Aq = torch.einsum("bij,bj->bi", A, qq)
            BTp = torch.einsum("bij,bi->bj", B, pp)
            g = F.relu(Aq - (pp * Aq).sum(-1, keepdim=True))
            h = F.relu(BTp - (qq * BTp).sum(-1, keepdim=True))
            f = (g ** 2).sum(-1) + (h ** 2).sum(-1)
            with torch.no_grad():
                nc = g.max(-1).values + h.max(-1).values
                better = nc < best[0]
                best = (torch.where(better, nc, best[0]),
                        torch.where(better[:, None], pp, best[1]), torch.where(better[:, None], qq, best[2]))
            opt.zero_grad()
            f.sum().backward()
            opt.step()
    return best[1], best[2]


def get_device(choice="auto"):
    """'auto' : GPU CUDA si disponible (ex. RTX 3060), sinon CPU."""
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(choice)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[device] GPU : {torch.cuda.get_device_name(dev)}")
    else:
        print("[device] CPU (aucun GPU CUDA détecté)")
    return dev


def n_params(model):
    return sum(p.numel() for p in model.parameters())
