"""Predict an image with all Keras and PyTorch models, using 64x64 tiles."""
import sys
from functools import lru_cache
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
import torch
from PIL import Image

SRC = Path(__file__).resolve().parents[1]
KERAS_CKPT = SRC / "keras_pipeline" / "checkpoints"
TORCH_DIR = SRC / "pytorch_pipeline"

sys.path.insert(0, str(TORCH_DIR))
from models.custom_models import get_models  # PyTorch architectures

NAMES = ["M1_baseline", "M2_dense", "M3_batchnorm", "M4_bn_dense", "M5_deeper"]
TILE = 64  # input size of the models

# Let TensorFlow take GPU memory only when needed
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)


@lru_cache(maxsize=1)  # load the 10 models only once
def load_models():
    keras_models = {n: keras.models.load_model(KERAS_CKPT / f"best_{n}.keras", compile=False)
                    for n in NAMES}
    torch_models = get_models()
    for name, model in torch_models.items():
        path = TORCH_DIR / "checkpoints" / f"best_{name}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
    return keras_models, torch_models


def positions(length):
    """Tile start positions; the last tile overlaps to cover the border."""
    starts = list(range(0, length - TILE + 1, TILE))
    if starts[-1] != length - TILE:
        starts.append(length - TILE)
    return starts


def split_into_tiles(img):
    """Return an array (N, 64, 64, 3) with pixels in [0, 1]."""
    # Only images smaller than one tile are enlarged
    if min(img.size) < TILE:
        img = img.resize((max(img.width, TILE), max(img.height, TILE)))
    pixels = np.asarray(img, dtype="float32") / 255.0
    return np.stack([pixels[y:y + TILE, x:x + TILE]
                     for y in positions(img.height)
                     for x in positions(img.width)])


def summarize(framework, name, probs):
    """Average the tile probabilities of one model."""
    mean = float(probs.mean())
    return {"framework": framework, "model": name,
            "class": "agricultural" if mean >= 0.5 else "non agricultural",
            "mean_probability": mean,                      # probability of 'agricultural'
            "agri_tiles": float((probs >= 0.5).mean()),    # share of agricultural tiles
            "tiles": len(probs),
            "probs": probs}  # per-tile probabilities, used by the app heatmap


def predict(image_path):
    """Return one summary per model (10 in total)."""
    keras_models, torch_models = load_models()
    tiles = split_into_tiles(Image.open(image_path).convert("RGB"))

    results = [summarize("Keras", n, m.predict(tiles, batch_size=64, verbose=0).ravel())
               for n, m in keras_models.items()]

    batches = torch.from_numpy(tiles).permute(0, 3, 1, 2).split(64)  # (N, C, H, W)
    with torch.no_grad():
        for name, model in torch_models.items():
            probs = torch.cat([torch.sigmoid(model(b)) for b in batches])
            results.append(summarize("PyTorch", name, probs.numpy().ravel()))
    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python predict.py <image_path>")
    results = predict(sys.argv[1])
    print(f"Tiles: {results[0]['tiles']}")
    print(f"{'Framework':9} {'Model':13} {'Class':17} {'Mean P(agri)':>12} {'Agri tiles':>11}")
    for r in results:
        print(f"{r['framework']:9} {r['model']:13} {r['class']:17} "
              f"{r['mean_probability']:>12.2%} {r['agri_tiles']:>11.2%}")