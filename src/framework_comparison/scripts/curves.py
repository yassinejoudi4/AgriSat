"""Compare validation loss curves, one panel per model."""
import pandas as pd
import matplotlib.pyplot as plt

from common import COLORS, FIGURES, SRC, write_section


def main():
    history = {name: pd.read_csv(SRC / f"{name.lower()}_pipeline/reports/history.csv")
               for name in COLORS}
    models = sorted(history["Keras"]["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.5), sharey=True)
    for ax, model in zip(axes, models):
        for name, df in history.items():
            run = df[df["model"] == model]
            ax.plot(run["epoch"], run["val_loss"], color=COLORS[name], label=name)
        ax.set_title(model)
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")  # loss values differ by orders of magnitude
    axes[0].set_ylabel("Validation loss (log)")
    axes[0].legend()
    plt.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    plt.savefig(FIGURES / "loss_curves.png", dpi=150)
    plt.close()
    write_section("curves", "## Learning curves\n\n![Loss curves](figures/loss_curves.png)")
    print("Curves section updated")


if __name__ == "__main__":
    main()