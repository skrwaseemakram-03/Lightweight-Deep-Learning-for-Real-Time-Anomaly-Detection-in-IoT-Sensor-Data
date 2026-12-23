from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import ensure_directories, load_config, path_from_config
from src.metrics import binary_metrics
from src.profiling import latency_profile
from src.tf_utils import require_tensorflow


def predict_tflite(interpreter, X: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    scores = []
    for row in X:
        batch = row.reshape(1, -1).astype(input_details["dtype"])
        if input_details["dtype"] == np.int8:
            scale, zero = input_details["quantization"]
            batch = (row.reshape(1, -1) / scale + zero).round().astype(np.int8)
        interpreter.set_tensor(input_details["index"], batch)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"]).ravel()[0]
        if output_details["dtype"] == np.int8:
            scale, zero = output_details["quantization"]
            output = (float(output) - zero) * scale
        scores.append(float(output))
    return np.array(scores)


def load_threshold(processed_dir, outputs_dir, threshold: float | None) -> float:
    if threshold is not None:
        return float(threshold)
    metrics_path = outputs_dir / "tables" / "mlp_metrics.json"
    if metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return float(data["test"].get("threshold", 0.5))
    return 0.5


def evaluate_tflite(config_path: str = "configs/base.yaml", threshold: float | None = None) -> pd.DataFrame:
    tf = require_tensorflow()
    cfg = load_config(config_path)
    ensure_directories(cfg)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    tflite_dir = path_from_config(cfg, "paths", "tflite_model_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    threshold = load_threshold(processed_dir, outputs_dir, threshold)
    X_test = np.load(processed_dir / "X_test.npy").astype("float32")
    y_test = np.load(processed_dir / "y_test.npy")
    rows = []
    for model_path in sorted(tflite_dir.glob("*.tflite")):
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        scores = predict_tflite(interpreter, X_test)
        metrics = binary_metrics(y_test, scores, float(threshold))
        latency_sample = X_test[: min(16, len(X_test))]
        profile = latency_profile(lambda x: predict_tflite(interpreter, x), latency_sample[:1])
        rows.append({"model": model_path.name, "size_bytes": model_path.stat().st_size, **metrics, **profile})
    df = pd.DataFrame(rows)
    df.to_csv(tables_dir / "tflite_metrics.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    print(evaluate_tflite(args.config, args.threshold))


if __name__ == "__main__":
    main()
