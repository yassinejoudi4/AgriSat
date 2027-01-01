# Prédiction (`predict.py`)

Classe une image (agricole ou non) avec les 10 modèles : 5 Keras et 5 PyTorch.

## Logique

1. L'image est découpée en tuiles de 64×64. La dernière tuile de chaque ligne ou colonne chevauche la précédente pour couvrir les bords. Une image plus petite est d'abord agrandie.
2. Les pixels sont normalisés dans [0, 1].
3. Chaque modèle calcule la probabilité « agricole » de chaque tuile.
4. Les résultats sont résumés par modèle.

| Colonne | Signification |
|---|---|
| Class | `agricultural` si la moyenne est ≥ 50 % |
| Mean P(agri) | probabilité moyenne « agricole » des tuiles |
| Agri tiles | part des tuiles classées agricoles (≥ 50 %) |

## Exécution

Prérequis : l'environnement virtuel activé et les 10 checkpoints présents (ils ne sont pas dans Git).

```bash
cd ~/AgriSat
source .venv/bin/activate
python src/inference/predict.py "/chemin/vers/image.png"
```

## Limite

Les résultats sont peu fiables si l'image diffère des données d'entraînement (source, zoom, capture d'écran).
