"""verifier_gpu.py - Vérifie l'installation (PyTorch, CUDA, GPU) avant de lancer le projet."""
import sys

print("Python :", sys.version.split()[0])
try:
    import numpy, scipy, matplotlib
    print("numpy", numpy.__version__, "| scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)
except ImportError as e:
    sys.exit(f"Paquet manquant : {e.name}  ->  pip install -r requirements.txt")
try:
    import torch
except ImportError:
    sys.exit("PyTorch absent : voir README, étape 3")
print("PyTorch :", torch.__version__, "| compilé pour CUDA :", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU détecté :", torch.cuda.get_device_name(0),
          f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} Go)")
    x = torch.randn(2048, 2048, device="cuda")
    print("Test de calcul sur GPU : OK", float((x @ x).sum()) is not None)
else:
    print("ATTENTION : aucun GPU CUDA visible. Le projet fonctionne quand même sur CPU (plus lent).")
    if torch.version.cuda is None:
        print("  -> votre PyTorch est la version CPU : réinstallez la version CUDA (README, étape 3).")
