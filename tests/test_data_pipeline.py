from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.build_dataset import build_dataset, feature_columns_from_dataset
from src.discover_files import discover
from src.preprocess import preprocess_dataset
from src.split_data import split_dataset


def write_csv(path: Path, offset: float, rows: int = 12, cols: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {f"f{i}": np.arange(rows, dtype=float) + offset + i for i in range(cols)}
    pd.DataFrame(data).to_csv(path, index=False)


def write_config(tmp_path: Path) -> Path:
    raw = tmp_path / "data" / "raw"
    write_csv(raw / "Provision_PT_737E" / "benign_traffic.csv", 0)
    write_csv(raw / "Provision_PT_737E" / "mirai" / "ack.csv", 100)
    write_csv(raw / "Provision_PT_737E" / "bashlite" / "combo.csv", 200)
    cfg = {
        "project": {"seed": 7, "dataset_id": "dummy", "device_keywords": ["provision", "pt", "737e"]},
        "paths": {
            "raw_dir": str(raw),
            "interim_dir": str(tmp_path / "data" / "interim"),
            "processed_dir": str(tmp_path / "data" / "processed"),
            "manifest_dir": str(tmp_path / "data" / "manifests"),
            "outputs_dir": str(tmp_path / "outputs"),
            "sklearn_model_dir": str(tmp_path / "models" / "sklearn"),
            "keras_model_dir": str(tmp_path / "models" / "keras"),
            "tflite_model_dir": str(tmp_path / "models" / "tflite"),
        },
        "dataset": {"sample_total_rows": None, "min_rows_per_file": 1, "feature_count": 5},
        "splits": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "preprocessing": {"scaler": "standard", "feature_set": "all"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_data_pipeline_creates_disjoint_preprocessed_arrays(tmp_path: Path) -> None:
    cfg = write_config(tmp_path)
    manifest = discover(str(cfg))
    assert set(manifest["family"]) == {"benign", "mirai", "bashlite"}
    df = build_dataset(str(cfg))
    assert len(feature_columns_from_dataset(df)) == 5
    train_idx, val_idx, test_idx = split_dataset(str(cfg))
    assert not (set(train_idx) & set(val_idx))
    assert not (set(train_idx) & set(test_idx))
    report = preprocess_dataset(str(cfg))
    assert report["fit_scope"] == "training split only"
    processed = tmp_path / "data" / "processed"
    assert np.load(processed / "X_train.npy").shape[1] == 5
    assert (processed / "preprocessor.joblib").exists()
