from __future__ import annotations

import argparse

import pandas as pd

from src.build_dataset import feature_columns_from_dataset
from src.config import ensure_directories, load_config, path_from_config


def audit_dataset(config_path: str = "configs/base.yaml") -> dict[str, str]:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(processed_dir / "provision_multiclass.parquet")
    features = feature_columns_from_dataset(df)
    audit = pd.DataFrame(
        {
            "feature": features,
            "dtype": [str(df[c].dtype) for c in features],
            "missing": [int(df[c].isna().sum()) for c in features],
            "zero_variance": [bool(df[c].nunique(dropna=True) <= 1) for c in features],
            "min": [float(df[c].min()) for c in features],
            "max": [float(df[c].max()) for c in features],
        }
    )
    audit.to_csv(tables_dir / "dataset_audit.csv", index=False)
    df.groupby(["botnet_family", "attack_category"]).size().reset_index(name="rows").to_csv(
        tables_dir / "class_distribution.csv", index=False
    )
    return {"audit": str(tables_dir / "dataset_audit.csv"), "class_distribution": str(tables_dir / "class_distribution.csv")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(audit_dataset(args.config))


if __name__ == "__main__":
    main()
