"""tableaux.py - Tableaux de synthèse (texte Markdown) calculés à partir des résultats (resultats/donnees/*.json)."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from chemins import DONNEES as RES, FIGURES  # noqa: E402

LIB = {"NashFormer": "NashFormer (seul)", "NashFormer-C": "NashFormer-C (v1)", "NashNet-C": "NashNet-C (v2)",
       "lemke_howson": "Lemke-Howson", "pns": "PNS", "qre": "QRE", "optimisation": "Optimisation",
       "hybride": "Hybride (P. I)"}
VUE = {"oui": "oui", "partiel": "proche", "non": "**non**"}


def _load(n):
    p = os.path.join(RES, n)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f} %"


def _ms(x):
    if x is None or np.isnan(x):
        return "–"
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def table(entete, lignes):
    s = "| " + " | ".join(entete) + " |\n|" + "|".join(["---"] * len(entete)) + "|\n"
    return s + "".join("| " + " | ".join(map(str, l)) + " |\n" for l in lignes)


def section_familles(D):
    cfg, R = D["config"], D["resume"]
    fams, meths, tailles = cfg["familles"], cfg["methodes"], cfg["tailles"]
    s = [f"Jeux : {len(fams)} familles x tailles {tailles} x {cfg['n']} jeux ({cfg.get('n_grand', cfg['n'])} au-delà de 64x64) "
         f"= {len(D['jeux'])} jeux, "
         f"chaque méthode lancée un jeu à la fois (machine : {cfg['device']}). « Exact » = ε < 1e-6.\n"]

    def moy(f, m, ts=None):
        v = [R[f][str(t)][m]["exact"] for t in (ts or tailles) if m in R[f].get(str(t), {})]
        return float(np.mean(v)) if v else None

    s.append("**% d'équilibres exacts, moyenne sur toutes les tailles** (vue = famille vue à l'entraînement des réseaux)\n")
    s.append(table(["famille", "vue"] + [LIB.get(m, m) for m in meths],
                   [[f, VUE[cfg["vue_entrainement"][f]]] + [_pct(moy(f, m)) for m in meths] for f in fams]))
    big = tailles[-1]
    s.append(f"\n**% exacts et temps moyen (ms) à la plus grande taille, {big}x{big}**\n")
    s.append(table(["famille"] + [LIB.get(m, m) for m in meths],
                   [[f] + [f"{_pct(R[f][str(big)][m]['exact'])} · {_ms(R[f][str(big)][m]['temps_ms'])}"
                           if m in R[f].get(str(big), {}) else "–" for m in meths] for f in fams]))
    # analyse automatique
    s.append("\n**Lecture (auto)**\n")
    for m in ("NashNet-C", "NashFormer-C", "lemke_howson", "hybride"):
        if m not in meths:
            continue
        faibles = [(f, moy(f, m)) for f in fams if moy(f, m) is not None and moy(f, m) < 0.95]
        vues = [moy(f, m) for f in fams if cfg["vue_entrainement"][f] != "non" and moy(f, m) is not None]
        jamais = [moy(f, m) for f in fams if cfg["vue_entrainement"][f] == "non" and moy(f, m) is not None]
        txt = f"- {LIB[m]} : {_pct(np.mean(vues)) if vues else '–'} d'exacts sur les familles vues, " \
              f"{_pct(np.mean(jamais)) if jamais else '–'} sur les familles jamais vues"
        txt += (" ; points faibles : " + ", ".join(f"{f} ({_pct(v)})" for f, v in faibles)) if faibles else \
            " ; au moins 95 % sur toutes les familles"
        s.append(txt + ".")
    return "\n".join(s)


def section_ablation(A):
    V, tailles = A["variantes"], [str(t) for t in A["config"]["tailles"]]
    s = [f"Chaque variante est ré-entraînée avec {A['config']['steps']} pas (mêmes données, même machine), "
         f"puis testée sur {A['config']['n']} jeux par taille (tailles {', '.join(tailles)} ; l'entraînement "
         "s'arrête à 6x6 : les tailles supérieures testent aussi la généralisation en taille).\n"]
    cm = A.get("complet_moyenne")
    lignes = []
    if cm:
        lignes.append(["**complet (moy. ± écart-type, 3 graines)**"]
                      + [f"{cm[t]['eps'][0]:.4f} ± {cm[t]['eps'][1]:.4f}" for t in tailles]
                      + [f"{100 * cm[t]['exact_certifie'][0]:.0f} ± {100 * cm[t]['exact_certifie'][1]:.0f} %"
                         for t in tailles] + ["–"])
    for k, v in V.items():
        if k.startswith("complet") and cm:
            continue
        lignes.append([k.replace("_", " ")] + [f"{v['par_taille'][t]['eps']:.4f}" for t in tailles]
                      + [_pct(v["par_taille"][t]["exact_certifie"]) for t in tailles] + [f"{v['equivariance']:.0e}"])
    s.append(table(["variante"] + [f"ε {t}x{t}" for t in tailles] + [f"exacts {t}x{t}" for t in tailles]
                   + ["erreur d'équivariance"], lignes))
    if cm:
        s.append("\n**Lecture (auto)** : un écart est jugé significatif s'il dépasse 2 écarts-types entre graines "
                 "du modèle complet.\n")
        for k, v in V.items():
            if k.startswith("complet"):
                continue
            d = [v["par_taille"][t]["eps"] - cm[t]["eps"][0] for t in tailles]
            sig = [abs(x) > 2 * max(cm[t]["eps"][1], 1e-4) for x, t in zip(d, tailles)]
            rel = np.mean([v["par_taille"][t]["eps"] / max(cm[t]["eps"][0], 1e-9) for t in tailles])
            if not any(sig):
                verdict = "pas d'écart significatif sur ε"
            elif rel > 1:
                verdict = f"ε multiplié par {rel:.1f} en moyenne : le composant retiré est utile"
            else:
                verdict = f"ε divisé par {1 / rel:.1f} en moyenne : la variante fait MIEUX sur ce critère"
            s.append(f"- {A['config']['descriptions'].get(k, k)} : {verdict}.")
    if "iterations_test" in A:
        it = A["iterations_test"]
        s.append("\n**Itérations au test (modèle complet entraîné avec T = 4)** : ε moyen selon T\n")
        s.append(table(["taille"] + [f"T={T}" for T in it["T"]],
                       [[f"{t}x{t}"] + [f"{x:.4f}" for x in e] for t, e in it["eps"].items()]))
    if "certification" in A:
        s.append("\n**Niveaux de certification** : % d'équilibres exacts\n")
        s.append(table(["taille", "aucune (réseau seul)", "supports top-k", "top-k + L-BFGS (finale)"],
                       [[f"{t}x{t}", _pct(c["aucune"]), _pct(c["supports_topk"]), _pct(c["topk_plus_lbfgs"])]
                        for t, c in A["certification"].items()]))
    if "partie3" in A:
        P = A["partie3"]
        ts = sorted({t for v in P.values() for t in v}, key=int)
        ts = [t for t in ts if int(t) >= 16] or ts
        s.append("\n**Composants de la partie 2** (repris de resultats/donnees/echelle.json) : % exacts\n")
        s.append(table(["étape"] + [f"{t}x{t}" for t in ts], [[k] + [_pct(v.get(t)) for t in ts] for k, v in P.items()]))
    return "\n".join(s)


def section_selecteur(S):
    meths = S["methodes"]
    k, f = S["kfold"], S["famille"]
    s = ["Candidates : les méthodes de base. L'hybride de la partie 1 n'est pas candidate : c'est déjà un portefeuille "
         "**écrit à la main** ; on compare donc un portefeuille **appris** à un portefeuille conçu par un expert, "
         "sur les mêmes briques. L'hybride sert aussi de filet de sécurité.\n",
         f"Pré-solveur (idée de SATzilla) : Lemke-Howson est lancé d'abord avec un budget de "
         f"{S.get('budget_presolveur_ms', 2)} ms ; s'il échoue ou dépasse le budget, on calcule les caractéristiques et on "
         "lance la méthode choisie.\n",
         f"{S['n_jeux']} jeux (ceux de IV.1), {len(meths)} méthodes candidates, modèle : "
         f"{'forêt aléatoire' if S['modele'] == 'foret' else 'arbre de décision'} "
         f"(une prédiction : {S.get('temps_prediction_ms', float('nan')):.2f} ms), {len(S['caracteristiques'])} "
         "caractéristiques. Coût = temps, + temps de l'hybride si la méthode choisie échoue (résultat toujours exact) ; "
         "le temps des caractéristiques et de la prédiction est compté pour le sélecteur.\n"]
    lignes = [[LIB.get(m, m), _ms(S["seules"][m]["temps_ms_avec_secours"]), _pct(S["seules"][m]["exact_sans_secours"]),
               _pct(S["oracle_repartition"].get(m))] for m in S["seules"]]
    lignes.sort(key=lambda l: float(l[1]) if l[1] != "–" else 1e9)
    s.append(table(["méthode seule", "temps moyen (ms)", "exacts sans secours", "meilleure pour (% des jeux)"], lignes))

    def fos(x):
        if x is None:
            return "n/a (SBS déjà quasi optimale)"
        return f"{100 * x:.0f} %" if x >= 0 else "négatif (plus lent que la SBS)"
    s.append("\n" + table(["", "validation croisée (familles vues)", "famille jamais vue"], [
        ["SBS (meilleure méthode unique)", f"{_ms(k['global']['temps_sbs_ms'])} ms ({k['sbs_le_plus_frequent']})",
         f"{_ms(f['global']['temps_sbs_ms'])} ms"],
        ["hybride de la partie 1 (portefeuille écrit à la main)", f"{_ms(k['global'].get('temps_hybride_ms', np.nan))} ms",
         f"{_ms(f['global'].get('temps_hybride_ms', np.nan))} ms"],
        ["**sélecteur appris**", f"**{_ms(k['global']['temps_selecteur_ms'])} ms**", f"**{_ms(f['global']['temps_selecteur_ms'])} ms**"],
        ["**pré-solveur LH + sélecteur**", f"**{_ms(k['global'].get('temps_presolveur_selecteur_ms', np.nan))} ms**",
         f"**{_ms(f['global'].get('temps_presolveur_selecteur_ms', np.nan))} ms**"],
        ["oracle (VBS)", f"{_ms(k['global']['temps_vbs_ms'])} ms", f"{_ms(f['global']['temps_vbs_ms'])} ms"],
        ["fossé comblé (pré-solveur + sélecteur)", fos(k["global"].get("fosse_comble_presolveur")),
         fos(f["global"].get("fosse_comble_presolveur"))],
        ["jeux résolus par le pré-solveur", _pct(k["global"].get("resolus_par_presolveur")), ""],
        ["fossé comblé (sélecteur seul)", fos(k["global"]["fosse_comble"]), fos(f["global"]["fosse_comble"])],
        ["choix optimal (à 5 % près)", _pct(k["global"]["choix_optimal"]), _pct(f["global"]["choix_optimal"])],
        ["exacts sans le secours", _pct(k["global"]["exact_sans_secours"]), _pct(f["global"]["exact_sans_secours"])],
        ["temps caractéristiques + prédiction", f"{_ms(k['global']['temps_carac_ms'])} ms", ""]]))
    pt = k["par_taille"]
    s.append("\n**Par taille (validation croisée)** : temps moyen en ms\n")
    s.append(table(["taille", "SBS", "hybride (à la main)", "sélecteur", "pré-solveur + sélecteur", "oracle"],
                   [[f"{t}x{t}", _ms(v["temps_sbs_ms"]), _ms(v.get("temps_hybride_ms", np.nan)), _ms(v["temps_selecteur_ms"]),
                     _ms(v.get("temps_presolveur_selecteur_ms", np.nan)), _ms(v["temps_vbs_ms"])]
                    for t, v in sorted(pt.items(), key=lambda x: int(x[0]))]))
    s.append("\n**Caractéristiques les plus utiles** : " + ", ".join(
        f"{a} ({b:.2f})" for a, b in list(S["importance"].items())[:6]) + "\n")
    if "arbre_lisible" in S:
        s.append("**Règles apprises (arbre de profondeur 3, cible = méthode de l'oracle)**\n\n```\n"
                 + S["arbre_lisible"] + "```\n")
    g = k["global"]
    s.append("**Lecture (auto)**\n")
    if "temps_hybride_ms" in g:
        rh = g["temps_selecteur_ms"] / g["temps_hybride_ms"]
        s.append(f"- Sélecteur appris contre hybride écrit à la main : {_ms(g['temps_selecteur_ms'])} ms contre "
                 f"{_ms(g['temps_hybride_ms'])} ms ({'plus rapide' if rh < 0.97 else 'plus lent' if rh > 1.03 else 'équivalent, à 3 % près'}).")
    for cle, nom in (("temps_selecteur_ms", "Le sélecteur seul"), ("temps_presolveur_selecteur_ms", "Le pré-solveur + sélecteur")):
        if cle not in g:
            continue
        if g[cle] < g["temps_sbs_ms"]:
            s.append(f"- {nom} est {g['temps_sbs_ms'] / g[cle]:.2f} fois plus rapide en moyenne que la meilleure "
                     f"méthode unique ({k['sbs_le_plus_frequent']}), sans perdre l'exactitude.")
        else:
            s.append(f"- {nom} ne bat pas en moyenne la meilleure méthode unique ({k['sbs_le_plus_frequent']}) : "
                     "sur les petits jeux, choisir coûte autant que résoudre. Voir le détail par taille.")
        gagnes = [t for t, v in pt.items() if v.get(cle, np.inf) < v["temps_sbs_ms"]]
        if gagnes:
            s.append(f"  Il est plus rapide que la SBS pour les tailles {', '.join(sorted(gagnes, key=int))}.")
    return "\n".join(s)
