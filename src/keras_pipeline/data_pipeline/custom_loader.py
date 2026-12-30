"""Custom data loader: same settings and split as the built-in pipeline."""
import math
import os
import keras
import numpy as np
from keras import layers

from data_loader import DATA_DIR  # reuse the same dataset path

CLASSES = ["class_0_non_agri", "class_1_agri"]  # index = label


def list_images(seed=42):
    """Return train, validation and test (path, label) lists (70/15/15)."""
    samples = []
    for label, name in enumerate(CLASSES):
        folder = os.path.join(DATA_DIR, name)
        for file in sorted(os.listdir(folder)):  # stable order before shuffling
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                samples.append((os.path.join(folder, file), label))
    np.random.RandomState(seed).shuffle(samples)  # same shuffle as Keras
    cut = len(samples) - int(0.3 * len(samples))  # 70% train
    half = (len(samples) - cut) // 2              # 15% val, 15% test
    return samples[:cut], samples[cut:cut + half], samples[cut + half:]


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
    print([len(split) for split in list_images()])  # expected: [4200, 900, 900]