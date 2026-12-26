"""Custom data loader: same settings as the built-in pipeline, written by hand."""
import math
import os
import time
from pathlib import Path

import keras
import numpy as np
from keras import layers

from data_loader import DATA_DIR  # reuse the same dataset path

CLASSES = ["class_0_non_agri", "class_1_agri"]  # index = label


def list_images(seed=42, val_split=0.2):
    """Collect paths and labels, shuffle them, then split train/validation."""
    samples = []
    for label, name in enumerate(CLASSES):
        folder = os.path.join(DATA_DIR, name)
        for file in sorted(os.listdir(folder)):  # stable order before shuffling
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                samples.append((os.path.join(folder, file), label))
    np.random.default_rng(seed).shuffle(samples)  # reproducible shuffle
    cut = len(samples) - int(len(samples) * val_split)
    return samples[:cut], samples[cut:]


def custom_data_generator(samples, batch_size=32, target_size=(64, 64),
                          training=True, seed=42):
    """Yield (images, labels) batches indefinitely."""
    rng = np.random.default_rng(seed)
    augment = keras.Sequential([  # same augmentation as built-in
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.2, seed=seed),
        layers.RandomZoom(0.1, seed=seed),
    ])
    while True:
        # Shuffle only the training data
        order = rng.permutation(len(samples)) if training else np.arange(len(samples))
        for offset in range(0, len(samples), batch_size):
            batch = [samples[i] for i in order[offset:offset + batch_size]]
            images = np.stack([
                keras.utils.img_to_array(keras.utils.load_img(
                    path, target_size=target_size, interpolation="bilinear"))
                for path, _ in batch
            ]) / 255.0  # normalize to [0, 1]
            labels = np.array([label for _, label in batch], dtype="float32")
            if training:
                images = augment(images, training=True)
            yield images, labels.reshape(-1, 1)  # shape (batch, 1)


if __name__ == "__main__":
    train, val = list_images()
    steps = math.ceil(len(train) / 32)  # batches per epoch
    generator = custom_data_generator(train)

    for _ in range(steps):  # warm-up epoch
        next(generator)

    # Time one epoch
    start = time.perf_counter()
    n_images = sum(len(next(generator)[0]) for _ in range(steps))
    duration = time.perf_counter() - start

    # Append the result to the comparison report
    report = Path(__file__).with_name("compare_Custom_builtIn.md")
    with report.open("a", encoding="utf-8") as f:
        f.write(f"| custom | {n_images} | {duration:.2f} | {n_images / duration:.0f} |\n")
    print(f"Report updated: {report}")