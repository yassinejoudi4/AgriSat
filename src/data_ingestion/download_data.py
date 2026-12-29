"""Data ingestion: download and extract the satellite image dataset."""
from pathlib import Path

import tensorflow as tf

DATA_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/5vTzHBmQUaRNJQe5szCyKw/images-dataSAT.tar"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def main():
    (DATA_DIR / "raw").mkdir(parents=True, exist_ok=True)  # otherwise Keras falls back to /tmp
    # Download into data/raw and extract (skipped if already downloaded)
    path = tf.keras.utils.get_file(
        fname="images-dataSAT.tar",
        origin=DATA_URL,
        cache_dir=str(DATA_DIR),
        cache_subdir="raw",
        extract=True,
    )
    print(f"Dataset path: {path}")


if __name__ == "__main__":
    main()