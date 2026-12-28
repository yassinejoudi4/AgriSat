"""Generic functions: metrics, CSV reports and comparison curves."""
import matplotlib
matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics as skm


def evaluate_model(model, dataset):
    """Return validation metrics and confusion matrix values."""
    y_true, y_prob = [], []
    for images, labels in dataset:  # same loop keeps labels and predictions aligned
        y_true.extend(labels.numpy().ravel())
        y_prob.extend(model.predict_on_batch(images).ravel())
    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred).ravel()
    return {"val_loss": skm.log_loss(y_true, y_prob),
            "accuracy": skm.accuracy_score(y_true, y_pred),
            "precision": skm.precision_score(y_true, y_pred, zero_division=0),
            "recall": skm.recall_score(y_true, y_pred),
            "f1": skm.f1_score(y_true, y_pred),
            "auc": skm.roc_auc_score(y_true, y_prob),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def save_history(histories, report_dir):
    """Write one row per model and epoch to history.csv."""
    frames = []
    for name, history in histories.items():
        df = pd.DataFrame(history)
        for p in ("", "val_"):  # F1 from precision and recall
            pr, rc = df[f"{p}precision"], df[f"{p}recall"]
            df[f"{p}f1"] = 2 * pr * rc / (pr + rc + 1e-7)
        df.insert(0, "epoch", range(1, len(df) + 1))
        df.insert(0, "model", name)
        frames.append(df)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(report_dir / "history.csv", index=False)
    return result


def plot_metrics(history_df, figure_dir):
    """Save one validation curve figure per metric, comparing all models."""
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
    """Rank models by F1, save summary.csv and return the best model name."""
    df = pd.DataFrame(rows).sort_values(["f1", "params"], ascending=[False, True])
    df.to_csv(report_dir / "summary.csv", index=False)
    print(df.to_string(index=False))
    return df.iloc[0]["model"]