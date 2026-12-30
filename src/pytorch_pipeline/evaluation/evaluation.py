"""Generic functions: metrics, CSV reports and comparison curves."""
import matplotlib
matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn import metrics as skm


def compute_metrics(y_true, y_prob):
    """Return loss, classification metrics and confusion matrix."""
    y_pred = [int(p >= 0.5) for p in y_prob]
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"loss": skm.log_loss(y_true, y_prob, labels=[0, 1]),
            "accuracy": skm.accuracy_score(y_true, y_pred),
            "precision": skm.precision_score(y_true, y_pred, zero_division=0),
            "recall": skm.recall_score(y_true, y_pred),
            "f1": skm.f1_score(y_true, y_pred),
            "auc": skm.roc_auc_score(y_true, y_prob),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


@torch.no_grad()  # no gradients during evaluation
def evaluate_model(model, loader, device):
    """Evaluate a model on a validation or test loader."""
    model.eval()
    y_true, y_prob = [], []
    for images, labels in loader:
        y_prob += torch.sigmoid(model(images.to(device))).flatten().tolist()
        y_true += labels.tolist()
    return compute_metrics(y_true, y_prob)


def save_history(rows, report_dir):
    """Write one row per model and epoch to history.csv."""
    df = pd.DataFrame(rows)
    df.to_csv(report_dir / "history.csv", index=False)
    return df


def plot_metrics(history_df, figure_dir):
    """Save one validation curve per metric, comparing all models."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    for metric in ("loss", "accuracy", "precision", "recall", "f1", "auc"):
        plt.figure(figsize=(8, 5))
        for name, group in history_df.groupby("model"):
            plt.plot(group["epoch"], group[f"val_{metric}"], label=name)
        plt.title(f"Validation {metric}")
        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.legend()
        plt.savefig(figure_dir / f"{metric}.png", dpi=150)
        plt.close()


def save_summary(rows, report_dir):
    """Rank by F1 (then fewer params) and return the best model name."""
    df = pd.DataFrame(rows).sort_values(["f1", "params"], ascending=[False, True])
    df.to_csv(report_dir / "summary.csv", index=False)
    print(df.to_string(index=False))
    return df.iloc[0]["model"]