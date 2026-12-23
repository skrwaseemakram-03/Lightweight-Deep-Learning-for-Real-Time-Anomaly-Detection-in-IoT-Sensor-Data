from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import ensure_directories, load_config, path_from_config


def compare_models(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    baseline_path = tables_dir / "baseline_metrics.csv"
    if baseline_path.exists():
        rows.extend(pd.read_csv(baseline_path).to_dict("records"))
    for json_path in ["mlp_metrics.json", "autoencoder_metrics.json", "cnn1d_metrics.json"]:
        path = tables_dir / json_path
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))["test"]
            rows.append(data)
    if not rows:
        raise FileNotFoundError("No model metric files found under outputs/tables")
    df = pd.DataFrame(rows)
    df["selection_f1"] = df["f1"] if "f1" in df.columns else pd.NA
    if "test_f1" in df.columns:
        df["selection_f1"] = df["selection_f1"].fillna(df["test_f1"])
    df["selection_false_positive_rate"] = df.get("false_positive_rate", pd.Series([pd.NA] * len(df)))
    if "test_false_positive_rate" in df.columns:
        df["selection_false_positive_rate"] = df["selection_false_positive_rate"].fillna(df["test_false_positive_rate"])
    df["selection_latency_ms"] = df.get("median_ms", pd.Series([pd.NA] * len(df)))
    df["selection_size_bytes"] = df.get("model_size_bytes", pd.Series([pd.NA] * len(df)))
    df = df.sort_values(
        ["selection_f1", "selection_false_positive_rate", "selection_latency_ms", "selection_size_bytes"],
        ascending=[False, True, True, True],
    )
    df.to_csv(tables_dir / "model_selection_matrix.csv", index=False)
    best = df.iloc[0].to_dict()
    (tables_dir / "known_attack_model_selection.md").write_text(
        "Known-attack benchmark ranking based on the standard ordered split:\n\n"
        + "\n".join(f"- {k}: {v}" for k, v in best.items())
        + "\n\nUse `final_model_decision.md` after running `scripts/run_strict_experiments.py` for the submission recommendation.\n"
        + "\n",
        encoding="utf-8",
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(compare_models(args.config))


if __name__ == "__main__":
    main()
