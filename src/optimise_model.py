from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import ensure_directories, load_config, path_from_config
from src.metrics import threshold_sweep


def optimise_threshold(config_path: str = "configs/base.yaml", scores_path: str | None = None) -> pd.DataFrame:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    if scores_path is None:
        raise ValueError("Provide validation scores as a .npy file with --scores")
    y_val = np.load(path_from_config(cfg, "paths", "processed_dir") / "y_val.npy")
    scores = np.load(scores_path)
    sweep = pd.DataFrame(threshold_sweep(y_val, scores))
    sweep.to_csv(tables_dir / "threshold_sweep.csv", index=False)
    best = sweep.sort_values(["f1", "recall", "false_positive_rate"], ascending=[False, False, True]).iloc[0].to_dict()
    (tables_dir / "decision_threshold.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    return sweep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--scores", required=True)
    args = parser.parse_args()
    print(optimise_threshold(args.config, args.scores).head())


if __name__ == "__main__":
    main()
