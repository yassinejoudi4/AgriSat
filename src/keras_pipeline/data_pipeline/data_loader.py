"""Keras built-in data pipeline: load, normalize and augment satellite images."""
from pathlib import Path  # OS-independent file paths
import numpy as np
import keras
import tensorflow as tf
from keras import layers

# Project root: two levels above this file's folder
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "raw" / "images-dataSAT_extracted" / "images_dataSAT"


def load_datasets(img_size=(64, 64), batch_size=32, seed=42):
    """Return (train_ds, val_ds, test_ds) with a 70/15/15 split."""
    train_ds, rest_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR, label_mode="binary", image_size=img_size,
        batch_size=batch_size, validation_split=0.3, subset="both", seed=seed,
    )
    # Freeze the remaining 30% once, so val and test can never mix
    x, y = map(np.concatenate, zip(*rest_ds.as_numpy_iterator()))
    half = len(x) // 2

    normalize = layers.Rescaling(1.0 / 255)
    augment = keras.Sequential([  # training only
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.2, seed=seed),
        layers.RandomZoom(0.1, seed=seed),
    ])

    def make_eval(images, labels):
        ds = tf.data.Dataset.from_tensor_slices((images, labels)).batch(batch_size)
        return ds.map(lambda a, b: (normalize(a), b)).prefetch(tf.data.AUTOTUNE)

    train_ds = train_ds.map(lambda a, b: (augment(normalize(a), training=True), b),
                            num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    return train_ds, make_eval(x[:half], y[:half]), make_eval(x[half:], y[half:])


if __name__ == "__main__":
    print([int(ds.cardinality()) for ds in load_datasets()])  # batches per split