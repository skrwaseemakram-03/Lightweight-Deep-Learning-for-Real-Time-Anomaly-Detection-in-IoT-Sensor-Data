from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.build_dataset import feature_columns_from_dataset
from src.config import ensure_directories, load_config, path_from_config


def make_preprocessor(scaler_name: str) -> Pipeline:
    scaler = RobustScaler() if scaler_name == "robust" else StandardScaler()
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)])


def replace_infinities_with_nan(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[feature_columns] = out[feature_columns].replace([np.inf, -np.inf], np.nan)
    return out


def preprocess_dataset(config_path: str = "configs/base.yaml") -> dict[str, object]:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    df = pd.read_parquet(processed_dir / "provision_multiclass.parquet")
    feature_columns = feature_columns_from_dataset(df)
    df = replace_infinities_with_nan(df, feature_columns)

    train_idx = np.load(processed_dir / "train_indices.npy")
    val_idx = np.load(processed_dir / "validation_indices.npy")
    test_idx = np.load(processed_dir / "test_indices.npy")
    preprocessor = make_preprocessor(cfg["preprocessing"]["scaler"])
    X_train = preprocessor.fit_transform(df.loc[train_idx, feature_columns]).astype("float32")
    X_val = preprocessor.transform(df.loc[val_idx, feature_columns]).astype("float32")
    X_test = preprocessor.transform(df.loc[test_idx, feature_columns]).astype("float32")
    y_train = df.loc[train_idx, "binary_label"].to_numpy(dtype="int64")
    y_val = df.loc[val_idx, "binary_label"].to_numpy(dtype="int64")
    y_test = df.loc[test_idx, "binary_label"].to_numpy(dtype="int64")
    y_train_multi = df.loc[train_idx, "multiclass_label"].to_numpy(dtype="int64")
    y_val_multi = df.loc[val_idx, "multiclass_label"].to_numpy(dtype="int64")
    y_test_multi = df.loc[test_idx, "multiclass_label"].to_numpy(dtype="int64")

    for name, arr in {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "y_train_multiclass": y_train_multi,
        "y_val_multiclass": y_val_multi,
        "y_test_multiclass": y_test_multi,
    }.items():
        np.save(processed_dir / f"{name}.npy", arr)
    joblib.dump({"pipeline": preprocessor, "feature_columns": feature_columns}, processed_dir / "preprocessor.joblib")
    report = {
        "scaler": cfg["preprocessing"]["scaler"],
        "feature_count": len(feature_columns),
        "fit_scope": "training split only",
        "infinity_handling": "positive and negative infinity replaced with NaN before median imputation",
    }
    (processed_dir / "preprocessing_report.md").write_text("\n".join(f"- {k}: {v}" for k, v in report.items()) + "\n", encoding="utf-8")
    (processed_dir / "feature_columns.json").write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(preprocess_dataset(args.config))


if __name__ == "__main__":
    main()
