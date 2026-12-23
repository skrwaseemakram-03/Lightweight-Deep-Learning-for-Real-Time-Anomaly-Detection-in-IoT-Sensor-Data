from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import ensure_directories, load_config, path_from_config, seed_everything
from src.metrics import best_f1_threshold, binary_metrics
from src.profiling import file_size_bytes, latency_profile
from src.tf_utils import require_tensorflow


def train_mlp(config_path: str = "configs/mlp.yaml") -> dict[str, object]:
    tf = require_tensorflow()
    cfg = load_config(config_path)
    ensure_directories(cfg)
    seed_everything(int(cfg["project"]["seed"]))
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    model_dir = path_from_config(cfg, "paths", "keras_model_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    X_train, X_val, X_test = (np.load(processed_dir / f"{name}.npy") for name in ["X_train", "X_val", "X_test"])
    y_train, y_val, y_test = (np.load(processed_dir / f"{name}.npy") for name in ["y_train", "y_val", "y_test"])

    inputs = tf.keras.Input(shape=(X_train.shape[1],), name="features")
    x = inputs
    for units in cfg["model"]["hidden_units"]:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
        x = tf.keras.layers.Dropout(float(cfg["model"]["dropout"]))(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="compact_mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(float(cfg["model"]["learning_rate"])),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"), "accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=int(cfg["model"]["patience"]), restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", patience=3),
    ]
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=int(cfg["model"]["epochs"]),
        batch_size=int(cfg["model"]["batch_size"]),
        callbacks=callbacks,
        verbose=2,
    )
    val_scores = model.predict(X_val, verbose=0).ravel()
    threshold, val_metric = best_f1_threshold(y_val, val_scores)
    test_scores = model.predict(X_test, verbose=0).ravel()
    test_metric = binary_metrics(y_test, test_scores, threshold)
    model_path = model_dir / "mlp.keras"
    model.save(model_path)
    pd.DataFrame(history.history).to_csv(tables_dir / "mlp_history.csv", index=False)
    profile = latency_profile(lambda x: model.predict(x, verbose=0).ravel(), X_test[: min(128, len(X_test))])
    metrics = {"model": "mlp", "threshold": threshold, "params": model.count_params(), "model_size_bytes": file_size_bytes(model_path), **test_metric, **profile}
    (tables_dir / "mlp_metrics.json").write_text(json.dumps({"validation": val_metric, "test": metrics}, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mlp.yaml")
    args = parser.parse_args()
    print(train_mlp(args.config))


if __name__ == "__main__":
    main()
