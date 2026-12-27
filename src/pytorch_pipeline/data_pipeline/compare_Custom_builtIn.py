"""Compare built-in and custom data loaders, then write benchmark.md."""
import time
from pathlib import Path

# Importing runs each file (their check prints will appear)
from data_loader import train_loader as builtin_loader
from custom_loader import train_loader as custom_loader


def measure(loader):
    """Return (images, seconds) for one epoch, after a warm-up pass."""
    for _ in loader:  # warm-up: fills the file cache
        pass
    start = time.perf_counter()
    n_images = sum(len(x) for x, _ in loader)
    return n_images, time.perf_counter() - start


# Build the Markdown table
lines = ["# PyTorch data loading benchmark", "",
         "| Method | Images | Time per epoch (s) | Images/s |",
         "|---|---|---|---|"]

for name, loader in [("built-in", builtin_loader), ("custom", custom_loader)]:
    n, seconds = measure(loader)
    lines.append(f"| {name} | {n} | {seconds:.2f} | {n / seconds:.0f} |")

# Create (or overwrite) the report next to this script
report = Path(__file__).with_name("compare_Custom_builtIn.md")
report.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Report written: {report}")