from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.config import ensure_directories, load_config, path_from_config
from src.tf_utils import require_tensorflow


def convert_tflite(config_path: str = "configs/base.yaml", model_path: str = "models/keras/mlp.keras") -> list[dict[str, object]]:
    tf = require_tensorflow()
    cfg = load_config(config_path)
    ensure_directories(cfg)
    tflite_dir = path_from_config(cfg, "paths", "tflite_model_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    keras_model = tf.keras.models.load_model(model_path)
    X_train = np.load(path_from_config(cfg, "paths", "processed_dir") / "X_train.npy").astype("float32")
    rows: list[dict[str, object]] = []

    variants = [
        ("model_float32.tflite", []),
        ("model_float16.tflite", [tf.lite.Optimize.DEFAULT]),
        ("model_int8.tflite", [tf.lite.Optimize.DEFAULT]),
    ]
    for filename, optimizations in variants:
        converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
        converter.optimizations = optimizations
        if "float16" in filename:
            converter.target_spec.supported_types = [tf.float16]
        if "int8" in filename:
            def representative_dataset():
                for row in X_train[: min(256, len(X_train))]:
                    yield [row.reshape(1, -1).astype("float32")]

            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        output_path = tflite_dir / filename
        output_path.write_bytes(converter.convert())
        rows.append({"variant": filename, "path": str(output_path), "size_bytes": output_path.stat().st_size})
    with (tables_dir / "conversion_report.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["variant", "path", "size_bytes"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--model", default="models/keras/mlp.keras")
    args = parser.parse_args()
    print(convert_tflite(args.config, args.model))


if __name__ == "__main__":
    main()
