from __future__ import annotations

import argparse

import pandas as pd

from src.config import ensure_directories, load_config, path_from_config
from src.visualisation import save_class_distribution


def run_eda(config_path: str = "configs/base.yaml") -> dict[str, str]:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    figures_dir = path_from_config(cfg, "paths", "outputs_dir") / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(processed_dir / "provision_multiclass.parquet")
    output = figures_dir / "class_distribution.png"
    save_class_distribution(df, output)
    return {"class_distribution": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(run_eda(args.config))


if __name__ == "__main__":
    main()
