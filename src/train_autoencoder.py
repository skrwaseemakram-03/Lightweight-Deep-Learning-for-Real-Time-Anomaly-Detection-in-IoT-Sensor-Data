from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import ensure_directories, load_config, path_from_config, seed_everything
from src.metrics import best_f1_threshold, binary_metrics
from src.profiling import file_size_bytes
from src.tf_utils import require_tensorflow


def reconstruction_error(model, X: np.ndarray) -> np.ndarray:
    recon = model.predict(X, verbose=0)
    return np.mean(np.square(X - recon), axis=1)


def train_autoencoder(config_path: str = "configs/autoencoder.yaml") -> dict[str, object]:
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
    benign_train = X_train[y_train == 0]
    if len(benign_train) == 0:
        raise ValueError("Autoencoder training requires benign training records")

    inputs = tf.keras.Input(shape=(X_train.shape[1],), name="features")
    x = inputs
    for units in cfg["model"]["encoder_units"]:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
    for units in cfg["model"]["decoder_units"]:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
    outputs = tf.keras.layers.Dense(X_train.shape[1], activation="linear")(x)
    model = tf.keras.Model(inputs, outputs, name="shallow_autoencoder")
    model.compile(optimizer=tf.keras.optimizers.Adam(float(cfg["model"]["learning_rate"])), loss="mse")
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(cfg["model"]["patience"]), restore_best_weights=True)]
    history = model.fit(
        benign_train,
        benign_train,
        validation_data=(X_val[y_val == 0], X_val[y_val == 0]),
        epochs=int(cfg["model"]["epochs"]),
        batch_size=int(cfg["model"]["batch_size"]),
        callbacks=callbacks,
        verbose=2,
    )
    val_error = reconstruction_error(model, X_val)
    threshold, val_metric = best_f1_threshold(y_val, val_error)
    test_error = reconstruction_error(model, X_test)
    test_metric = binary_metrics(y_test, test_error, threshold)
    model_path = model_dir / "autoencoder.keras"
    model.save(model_path)
    pd.DataFrame(history.history).to_csv(tables_dir / "autoencoder_history.csv", index=False)
    result = {"model": "autoencoder", "threshold": threshold, "params": model.count_params(), "model_size_bytes": file_size_bytes(model_path), **test_metric}
    (tables_dir / "autoencoder_metrics.json").write_text(json.dumps({"validation": val_metric, "test": result}, indent=2), encoding="utf-8")
    (model_dir / "autoencoder_threshold.json").write_text(json.dumps({"threshold": threshold}, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/autoencoder.yaml")
    args = parser.parse_args()
    print(train_autoencoder(args.config))


if __name__ == "__main__":
    main()
