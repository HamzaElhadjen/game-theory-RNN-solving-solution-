"""style.py - Style commun des figures (parties I et II).

Palette catégorielle à ordre fixe (validée pour les daltonismes, voir README),
grille discrète, pas de bordures haute/droite, export PNG 150 dpi.
"""
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les figures sont écrites dans results/
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# ordre catégoriel fixe : bleu, orange, aqua, jaune, magenta, vert, violet, rouge
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS = "#9c9c9c"
TEXTE = "#191919"
TEXTE2 = "#666666"

# carte divergente (gains négatifs -> bleu, 0 -> gris clair, positifs -> orange)
DIVERGENTE = LinearSegmentedColormap.from_list("div", ["#1b5fae", "#f2f2f2", "#c4501a"])
# carte séquentielle mono-teinte (clair -> foncé)
SEQUENTIELLE = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9cc3f0", "#257de0", "#0d3d73"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelcolor": TEXTE, "axes.edgecolor": "#bbbbbb", "xtick.color": TEXTE2, "ytick.color": TEXTE2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 2, "lines.markersize": 5,
})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  figure -> {path}")
