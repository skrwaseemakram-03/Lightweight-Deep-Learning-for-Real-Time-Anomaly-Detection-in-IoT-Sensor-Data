from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config, path_from_config


def document_exclusion(config_path: str = "configs/gru.yaml") -> Path:
    cfg = load_config(config_path)
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    report = outputs_dir / "gru_exclusion_decision.md"
    report.write_text(
        "GRU training is intentionally optional. Use it only after constructing sequences from consecutive rows "
        "within the same source file; never train a GRU on shuffled independent rows.\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gru.yaml")
    args = parser.parse_args()
    print(f"Documented GRU exclusion/requirements at {document_exclusion(args.config)}")


if __name__ == "__main__":
    main()
