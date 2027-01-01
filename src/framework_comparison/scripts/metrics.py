"""Compare validation metrics of each model."""
from common import load_summaries, plot_bars, write_section

METRICS = ["accuracy", "precision", "recall", "f1", "auc", "val_loss"]


def main():
    data = load_summaries()
    lines = ["## Validation metrics"]
    for metric in METRICS:
        # Zoom on the top of the scale, except for the loss
        low = min(df[metric].min() for df in data.values())
        ylim = None if metric == "val_loss" else (max(0, low - 0.005), 1.001)
        title = metric if ylim is None else f"{metric} (zoomed axis)"
        lines.append(plot_bars(metric, data, title, ylim))
    write_section("metrics", "\n\n".join(lines))
    print("Metrics section updated")


if __name__ == "__main__":
    main()