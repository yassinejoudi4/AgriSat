"""Train all custom CNNs, checkpoint the best weights and launch evaluation."""
import sys
import time
from pathlib import Path

import keras

# Add keras_pipeline/ to the search path so sibling folders can be imported
KERAS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KERAS_DIR))

# folder.file imports: the origin of each function is explicit
from data_pipeline.data_loader import load_datasets
from evaluation.evaluation import evaluate_model, plot_metrics, save_history, save_summary
from models.custom_models import get_models

CHECKPOINT_DIR = KERAS_DIR / "checkpoints"
REPORT_DIR = KERAS_DIR / "reports"

def train_model(model, epochs=8, lr=1e-3, batch_size=32):
    """Train one model; return (history, best_model, val_ds, train_time)."""
    train_ds, val_ds, _ = load_datasets(batch_size=batch_size)
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall"),
                 keras.metrics.AUC(name="auc")],
    )
    best_path = CHECKPOINT_DIR / f"best_{model.name}.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4),
    ]
    start = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    duration = time.perf_counter() - start
    return history.history, keras.models.load_model(best_path), val_ds, duration


if __name__ == "__main__":
    keras.utils.set_random_seed(42)  # reproducibility
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    histories, rows = {}, []
    for model in get_models():
        history, best, val_ds, duration = train_model(model)
        histories[model.name] = history
        losses = history["val_loss"]
        rows.append({"model": model.name, "params": best.count_params(),
                     "layers": len(best.layers), "optimizer": "Adam", "lr": 1e-3,
                     "batch_size": 32, "epochs_run": len(losses),
                     "best_epoch": losses.index(min(losses)) + 1,
                     "train_time_s": round(duration, 1), **evaluate_model(best, val_ds)})

    plot_metrics(save_history(histories, REPORT_DIR), REPORT_DIR / "figures")
    best_name = save_summary(rows, REPORT_DIR)
    # Final, single evaluation of the selected model on the test set
    _, _, test_ds = load_datasets()
    best = keras.models.load_model(CHECKPOINT_DIR / f"best_{best_name}.keras")
    results = evaluate_model(best, test_ds)
    results["test_loss"] = results.pop("val_loss")
    (REPORT_DIR / "test_results.txt").write_text(f"{best_name}: {results}\n")
    print(best_name, results)
    best.summary()  # display the selected model's layers and parameters
    print({k: round(float(v), 4) for k, v in results.items()})  # readable output