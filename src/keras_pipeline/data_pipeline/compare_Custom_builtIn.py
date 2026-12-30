"""Compare built-in and custom Keras loaders, then write the report."""
import math
import time
from pathlib import Path

import numpy as np

from custom_loader import custom_data_generator, list_images
from data_loader import load_datasets


def timed_epoch(next_epoch):
    """Run a warm-up epoch, then return (images, seconds) for a second one."""
    for _ in next_epoch():
        pass
    start = time.perf_counter()
    n_images = sum(len(x) for x, _ in next_epoch())
    return n_images, time.perf_counter() - start


def main():
    train_ds, _, test_ds = load_datasets()
    train, _, test = list_images()

    # Check that both pipelines use the same test labels
    builtin_labels = np.concatenate([y for _, y in test_ds]).ravel()
    print("Same test split:", np.array_equal(builtin_labels, [label for _, label in test]))

    generator = custom_data_generator(train)
    steps = math.ceil(len(train) / 32)  # batches per epoch
    loaders = {"built-in": lambda: train_ds,
               "custom": lambda: (next(generator) for _ in range(steps))}

    lines = ["# Keras data loading benchmark", "",
             "| Method | Images | Time per epoch (s) | Images/s |",
             "|---|---|---|---|"]
    for name, next_epoch in loaders.items():
        n, seconds = timed_epoch(next_epoch)
        lines.append(f"| {name} | {n} | {seconds:.2f} | {n / seconds:.0f} |")

    report = Path(__file__).with_name("compare_Custom_builtIn.md")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report written: {report}")


if __name__ == "__main__":
    main()