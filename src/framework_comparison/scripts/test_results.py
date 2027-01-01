"""Compare final test results of the selected models."""
import re

from common import COLORS, SRC, write_section


def read_results(name):
    """Parse test_results.txt into (model name, {metric: value})."""
    text = (SRC / f"{name.lower()}_pipeline/reports/test_results.txt").read_text()
    model = text.split()[0].rstrip(":")
    # Handles both plain numbers and NumPy wrappers such as np.int64(429)
    pairs = re.findall(r"'(\w+)': (?:np\.\w+\()?([\d.eE+-]+)", text)
    return model, {key: float(value) for key, value in pairs}


def main():
    lines = ["## Test results (selected models)",
             "| Framework | Model | Accuracy | Precision | Recall | F1 | FP | FN |",
             "|---|---|---|---|---|---|---|---|"]
    for name in COLORS:
        model, r = read_results(name)
        lines.append(f"| {name} | {model} | {r['accuracy']:.4f} | {r['precision']:.4f} "
                     f"| {r['recall']:.4f} | {r['f1']:.4f} | {r['fp']:.0f} | {r['fn']:.0f} |")
    lines.append("\nTest images differ between frameworks: small gaps are not conclusive.")
    write_section("test", "\n".join(lines))
    print("Test section updated")


if __name__ == "__main__":
    main()