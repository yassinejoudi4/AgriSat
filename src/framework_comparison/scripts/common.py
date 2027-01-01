"""Shared helpers: read reports, draw grouped bars, update comparison.md."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # framework_comparison/
SRC = HERE.parent                           # project src/
REPORT = HERE / "comparison.md"
FIGURES = HERE / "figures"
COLORS = {"Keras": "red", "PyTorch": "green"}


def load_summaries():
    """Return {framework: summary table indexed by model name}."""
    return {name: pd.read_csv(SRC / f"{name.lower()}_pipeline/reports/summary.csv")
                    .set_index("model").sort_index()
            for name in COLORS}


def plot_bars(column, data, title, ylim=None):
    """Save one grouped bar chart (Keras vs PyTorch) and return its Markdown link."""
    FIGURES.mkdir(exist_ok=True)
    table = pd.DataFrame({name: df[column] for name, df in data.items()})
    ax = table.plot.bar(color=COLORS, figsize=(8, 4), rot=20)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    plt.tight_layout()
    plt.savefig(FIGURES / f"{column}.png", dpi=150)
    plt.close()
    return f"![{title}](figures/{column}.png)"


def write_section(key, content):
    """Create or replace one section of comparison.md."""
    start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    block = f"{start}\n{content}\n{end}"
    text = REPORT.read_text(encoding="utf-8") if REPORT.exists() else "# Keras vs PyTorch\n"
    pattern = re.escape(start) + ".*?" + re.escape(end)
    if start in text:
        text = re.sub(pattern, lambda _: block, text, flags=re.DOTALL)
    else:
        text += f"\n{block}\n"
    REPORT.write_text(text, encoding="utf-8")