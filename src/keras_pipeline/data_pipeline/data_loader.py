"""Keras built-in data pipeline: load, normalize and augment satellite images."""
from pathlib import Path  # OS-independent file paths

import keras
import tensorflow as tf
from keras import layers

# Project root: two levels above this file's folder
ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "raw" / "images-dataSAT_extracted" / "images_dataSAT"


def load_datasets(img_size=(64, 64), batch_size=32, seed=42):
    """Return (train_ds, val_ds) with an 80/20 split."""
    # Step 1: load images; labels come from the folder names
    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        label_mode="binary",      # 0 = non-agri, 1 = agri
        image_size=img_size,      # resize all images
        batch_size=batch_size,
        validation_split=0.2,     # 20% for validation
        subset="both",            # return both splits
        seed=seed,                # same split for every execution 
    )

    # Step 2: scale pixels from [0, 255] to [0, 1]
    normalize = layers.Rescaling(1.0 / 255)

    # Step 3: random transformations to reduce overfitting
    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.2, seed=seed),   # up to ±72 degrees
        layers.RandomZoom(0.1, seed=seed),       # up to ±10%
    ])

    # Step 4: augment training data only, never validation
    train_ds = train_ds.map(
        lambda x, y: (augment(normalize(x), training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,     # parallel processing
    )
    val_ds = val_ds.map(lambda x, y: (normalize(x), y))

    # Step 5: prepare the next batch while the model trains
    return train_ds.prefetch(tf.data.AUTOTUNE), val_ds.prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    import time
    train_ds, val_ds = load_datasets()

    # Warm-up pass: fills the OS file cache for a fairer timing
    for _ in train_ds:
        pass

    # Time one full pass over the training data
    start = time.perf_counter()
    n_images = sum(int(x.shape[0]) for x, _ in train_ds)
    duration = time.perf_counter() - start

    # Create compare.md with its table header if it does not exist
    report = Path(__file__).with_name("compare_Custom_builtIn.md")
    if not report.exists():
        report.write_text(
            "# Data loading comparison\n\n"
            "Batch 32, image size 64x64, split 80/20, seed 42, augmentation: flip, rotation, zoom.\n\n"
            "| Method | Train images | Time per epoch (s) | Images/s |\n"
            "|---|---|---|---|\n",
            encoding="utf-8",
        )

    # Append one result row per run
    with report.open("a", encoding="utf-8") as f:
        f.write(f"| built-in | {n_images} "
                f"| {duration:.2f} | {n_images / duration:.0f} |\n")

    print(f"Report updated: {report}")