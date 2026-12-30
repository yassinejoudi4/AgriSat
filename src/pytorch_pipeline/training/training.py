"""Train all CNNs, keep the best weights and evaluate the selected model."""
import sys
import time
from pathlib import Path

import torch
from torch import nn

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from data_pipeline.data_loader import load_datasets
from evaluation.evaluation import (compute_metrics, evaluate_model, plot_metrics,
                                   save_history, save_summary)
from models.custom_models import get_models

CHECKPOINT_DIR = PIPELINE_DIR / "checkpoints"
REPORT_DIR = PIPELINE_DIR / "reports"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_model(name, model, train_loader, val_loader, epochs=8, lr=1e-3, patience=4):
    """Train one model; return (history, best_model, best_epoch, train_time)."""
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)
    criterion = nn.BCEWithLogitsLoss()
    path = CHECKPOINT_DIR / f"best_{name}.pt"
    history, best_loss, best_epoch = [], float("inf"), 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        y_true, y_prob = [], []
        for images, labels in train_loader:
            images = images.to(DEVICE)
            target = labels.float().unsqueeze(1).to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            criterion(logits, target).backward()
            optimizer.step()
            y_true += labels.tolist()
            y_prob += torch.sigmoid(logits).detach().flatten().tolist()

        train = compute_metrics(y_true, y_prob)
        val = evaluate_model(model, val_loader, DEVICE)
        history.append({"model": name, "epoch": epoch, **train,
                        **{f"val_{k}": v for k, v in val.items()}})
        print(f"{name} epoch {epoch}: val_loss={val['loss']:.4f} val_f1={val['f1']:.4f}")

        if val["loss"] < best_loss:  # checkpoint
            best_loss, best_epoch = val["loss"], epoch
            torch.save(model.state_dict(), path)
        elif epoch - best_epoch >= patience:  # early stopping
            break

    duration = time.perf_counter() - start
    model.load_state_dict(torch.load(path, weights_only=True))
    return history, model, best_epoch, duration


if __name__ == "__main__":
    torch.manual_seed(42)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    print("Device:", DEVICE)
    train_loader, val_loader, test_loader = load_datasets()

    history, rows, trained = [], [], {}
    for name, model in get_models().items():
        h, best, best_epoch, duration = train_model(name, model, train_loader, val_loader)
        history += h
        trained[name] = best
        val = evaluate_model(best, val_loader, DEVICE)
        val["val_loss"] = val.pop("loss")
        rows.append({"model": name,
                     "params": sum(p.numel() for p in best.parameters()),
                     "layers": sum(not isinstance(m, (nn.ReLU, nn.Flatten)) for m in best),
                     "optimizer": "Adam", "lr": 1e-3, "batch_size": 32,
                     "epochs_run": len(h), "best_epoch": best_epoch,
                     "train_time_s": round(duration, 1), **val})

    plot_metrics(save_history(history, REPORT_DIR), REPORT_DIR / "figures")
    best_name = save_summary(rows, REPORT_DIR)

    # Single final evaluation on the test set
    results = evaluate_model(trained[best_name], test_loader, DEVICE)
    (REPORT_DIR / "test_results.txt").write_text(f"{best_name}: {results}\n")
    print(trained[best_name])
    print(best_name, results)