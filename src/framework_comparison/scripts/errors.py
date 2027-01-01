"""Compare false positives and false negatives of each model."""
from common import load_summaries, plot_bars, write_section


def main():
    data = load_summaries()
    lines = ["## Validation errors",
             "| Model | Keras FP | Keras FN | PyTorch FP | PyTorch FN |",
             "|---|---|---|---|---|"]
    keras, torch = data["Keras"], data["PyTorch"]
    for model in keras.index:
        lines.append(f"| {model} | {keras.fp[model]:.0f} | {keras.fn[model]:.0f} "
                     f"| {torch.fp[model]:.0f} | {torch.fn[model]:.0f} |")
    lines += ["", plot_bars("fp", data, "False positives"),
              "", plot_bars("fn", data, "False negatives")]
    write_section("errors", "\n".join(lines))
    print("Errors section updated")


if __name__ == "__main__":
    main()