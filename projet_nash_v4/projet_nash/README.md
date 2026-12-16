# Équilibre de Nash mixte : optimisation (partie 1) et réseau de neurones (partie 2)

```
projet_nash/
├── partie1/                          question 1 : équilibre de Nash par optimisation
│   ├── partie1_question1.ipynb       LE notebook de la partie 1 (code en cellules)
│   ├── nash_solver.py                solveur existant (importé par les deux notebooks)
│   └── resultats/
│       ├── figures/                  toutes les figures (PNG)
│       ├── resultats_execution.txt   tout ce que le notebook affiche, en texte
│       └── banc_essai.json           mesures brutes du banc d'essai
├── partie2/                          question 2 : réseau qui prédit l'équilibre
│   ├── partie2_question2.ipynb       LE notebook de la partie 2 (entraînement + tous les tests)
│   ├── *.py                          modules appelés par le notebook (modèles, entraînement, évaluations, figures)
│   ├── runs/                         modèles déjà entraînés (utilisés si ENTRAINER = False)
│   └── resultats/
│       ├── figures/                  toutes les figures (PNG)
│       ├── resultats_execution.txt   tout ce que le notebook affiche, en texte
│       └── donnees/                  mesures brutes (JSON)
├── verifier_gpu.py                   vérifie PyTorch + CUDA + la carte graphique
└── requirements.txt
```

## Lancer

1. `python -m pip install -r requirements.txt` (PyTorch CUDA est déjà installé ; sinon :
   `python -m pip install torch --index-url https://download.pytorch.org/whl/cu126`), puis `python verifier_gpu.py`.
2. Dans VS Code, ouvrir le dossier `projet_nash`, ouvrir un notebook, choisir le noyau Python où PyTorch CUDA est installé,
   puis **Run All**. Chaque notebook a ses réglages dans sa 2e cellule :
   * partie 1 : `RAPIDE` (essai en ~6 min ; complet ≈ 1 h 30 à 2 h 30, CPU seulement) ;
   * partie 2 : `RAPIDE`, `ENTRAINER` (True = entraîne tous les réseaux sur le GPU, dans `partie2/runs_gpu`), `DEVICE`.
3. Conseil : un premier passage avec `RAPIDE = True` pour vérifier que tout tourne, puis `RAPIDE = False`.

Lancer la partie 1 avant la partie 2 n'est pas nécessaire (la partie 2 importe seulement `partie1/nash_solver.py`).
Une exécution interrompue peut être relancée : le banc d'essai de la partie 1 et les entraînements de la partie 2 reprennent
là où ils s'étaient arrêtés (supprimer `partie1/resultats/banc_essai.json` ou `partie2/runs_gpu/` pour tout refaire).

Tailles de jeux testées dans les deux parties : **de 2×2 à 100×100**.
