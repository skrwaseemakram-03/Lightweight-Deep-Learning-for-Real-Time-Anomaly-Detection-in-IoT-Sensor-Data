from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.config import ensure_directories, load_config, path_from_config


def rank_features(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    X = np.load(processed_dir / "X_train.npy")
    y = np.load(processed_dir / "y_train.npy")
    feature_names = json.loads((processed_dir / "feature_columns.json").read_text(encoding="utf-8"))
    scores = mutual_info_classif(X, y, random_state=int(cfg["project"]["seed"]))
    ranking = pd.DataFrame({"feature": feature_names, "mutual_information": scores}).sort_values(
        "mutual_information", ascending=False
    )
    ranking.to_csv(tables_dir / "feature_rankings.csv", index=False)
    selected = {f"top_{n}": ranking["feature"].head(n).tolist() for n in [60, 30, 20, 10] if n <= len(ranking)}
    (processed_dir / "selected_features.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return ranking


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(rank_features(args.config).head(20))


if __name__ == "__main__":
    main()
