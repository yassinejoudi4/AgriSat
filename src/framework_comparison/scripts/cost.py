"""Compare model size and training cost."""
from common import load_summaries, plot_bars, write_section


def main():
    data = load_summaries()
    lines = ["## Training cost",
             "Keras counts BatchNorm statistics as parameters, PyTorch does not."]
    for column, title in [("params", "Parameters"), ("train_time_s", "Training time (s)"),
                          ("best_epoch", "Best epoch")]:
        lines.append(plot_bars(column, data, title))
    write_section("cost", "\n\n".join(lines))
    print("Cost section updated")


if __name__ == "__main__":
    main()