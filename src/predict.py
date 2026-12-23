from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT


def load_input(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p)
        return pd.DataFrame(arr)
    return pd.read_csv(p)


def load_deployment_threshold() -> float:
    metrics_path = PROJECT_ROOT / "outputs" / "tables" / "mlp_metrics.json"
    if metrics_path.exists():
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return float(data["test"].get("threshold", 0.5))
    tflite_metrics_path = PROJECT_ROOT / "outputs" / "tables" / "tflite_metrics.csv"
    if tflite_metrics_path.exists():
        metrics = pd.read_csv(tflite_metrics_path)
        row = metrics[metrics["model"].eq("model_float16.tflite")]
        if not row.empty:
            return float(row.iloc[0]["threshold"])
    return 0.5


def predict_tflite(tflite_path: Path, X: np.ndarray) -> tuple[np.ndarray, float]:
    try:
        import tensorflow as tf  # type: ignore
    except Exception as exc:
        raise RuntimeError("TensorFlow is required for TFLite inference. Use the Python 3.11 environment from README.") from exc

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    scores: list[float] = []
    start = time.perf_counter()
    for row in X:
        if input_details["dtype"] == np.int8:
            scale, zero = input_details["quantization"]
            batch = (row.reshape(1, -1) / scale + zero).round().astype(np.int8)
        else:
            batch = row.reshape(1, -1).astype(input_details["dtype"])
        interpreter.set_tensor(input_details["index"], batch)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"]).ravel()[0]
        if output_details["dtype"] == np.int8:
            scale, zero = output_details["quantization"]
            output = (float(output) - zero) * scale
        scores.append(float(output))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return np.array(scores), elapsed_ms


def predict_sklearn(X: np.ndarray) -> tuple[np.ndarray, float, str]:
    sklearn_candidates = sorted((PROJECT_ROOT / "models" / "sklearn").glob("*.joblib"))
    if not sklearn_candidates:
        raise FileNotFoundError("No TFLite or sklearn model found. Train models before running inference.")
    # Prefer the small, fast linear model for sklearn fallback inference.
    preferred = PROJECT_ROOT / "models" / "sklearn" / "logistic_regression.joblib"
    model_path = preferred if preferred.exists() else sklearn_candidates[0]
    bundle = joblib.load(model_path)
    model = bundle["model"]
    threshold = float(bundle.get("threshold", 0.5))
    return model.predict_proba(X)[:, 1], threshold, str(model_path)


def predict_batch(input_path: str | Path, output_path: str | Path | None = None) -> list[dict[str, object]]:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    pre = joblib.load(processed_dir / "preprocessor.joblib")
    feature_columns = pre["feature_columns"]
    df = load_input(input_path)
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing[:10]}")
    X = pre["pipeline"].transform(df[feature_columns]).astype("float32")
    tflite_path = PROJECT_ROOT / "models" / "tflite" / "model_float16.tflite"
    if tflite_path.exists():
        scores, elapsed_ms = predict_tflite(tflite_path, X)
        threshold = load_deployment_threshold()
        model_used = str(tflite_path)
    else:
        start = time.perf_counter()
        scores, threshold, model_used = predict_sklearn(X)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    results = [
        {
            "row": int(i),
            "model": model_used,
            "anomaly_probability": float(score),
            "threshold": threshold,
            "predicted_label": int(score >= threshold),
            "inference_time_ms": elapsed_ms / max(len(scores), 1),
        }
        for i, score in enumerate(scores)
    ]
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="outputs/predictions/sample_output.json")
    args = parser.parse_args()
    print(json.dumps(predict_batch(args.input, args.output), indent=2))


if __name__ == "__main__":
    main()
