"""chemins.py - Dossiers de sortie de la partie 2 (un seul endroit à modifier)."""
import os

ICI = os.path.dirname(os.path.abspath(__file__))
RESULTATS = os.path.join(ICI, "resultats")
DONNEES = os.path.join(RESULTATS, "donnees")      # mesures brutes (JSON), relues par les figures
FIGURES = os.path.join(RESULTATS, "figures")      # toutes les figures (PNG)
for _d in (DONNEES, FIGURES):
    os.makedirs(_d, exist_ok=True)
