from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import ensure_directories, load_config, path_from_config, seed_everything
from src.metrics import best_f1_threshold, binary_metrics
from src.profiling import file_size_bytes, latency_profile


def train_baselines(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    seed_everything(int(cfg["project"]["seed"]))
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    model_dir = path_from_config(cfg, "paths", "sklearn_model_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    profiles_dir = outputs_dir / "profiles"
    tables_dir.mkdir(parents=True, exist_ok=True)
    profiles_dir.mkdir(parents=True, exist_ok=True)

    X_train = np.load(processed_dir / "X_train.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    X_test = np.load(processed_dir / "X_test.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    y_val = np.load(processed_dir / "y_val.npy")
    y_test = np.load(processed_dir / "y_test.npy")

    models = {
        "logistic_regression": LogisticRegression(**cfg["baselines"]["logistic_regression"]),
        "random_forest": RandomForestClassifier(random_state=int(cfg["project"]["seed"]), **cfg["baselines"]["random_forest"]),
    }
    rows: list[dict[str, object]] = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start
        val_scores = model.predict_proba(X_val)[:, 1]
        threshold, val_metric = best_f1_threshold(y_val, val_scores)
        test_scores = model.predict_proba(X_test)[:, 1]
        test_metric = binary_metrics(y_test, test_scores, threshold)
        model_path = model_dir / f"{name}.joblib"
        joblib.dump({"model": model, "threshold": threshold}, model_path)
        profile = latency_profile(lambda x: model.predict_proba(x)[:, 1], X_test[: min(128, len(X_test))])
        rows.append(
            {
                "model": name,
                "train_seconds": train_seconds,
                "model_size_bytes": file_size_bytes(model_path),
                **{f"val_{k}": v for k, v in val_metric.items()},
                **{f"test_{k}": v for k, v in test_metric.items()},
                **profile,
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(tables_dir / "baseline_metrics.csv", index=False)
    (profiles_dir / "baseline_profile.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(train_baselines(args.config))


if __name__ == "__main__":
    main()
