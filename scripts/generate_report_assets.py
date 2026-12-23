from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compare_models import compare_models
from src.dataset_audit import audit_dataset
from src.exploratory_analysis import run_eda
from src.report_plots import generate_report_plots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    audit_dataset(args.config)
    run_eda(args.config)
    try:
        compare_models(args.config)
    except FileNotFoundError:
        pass
    generate_report_plots(args.config)
    print("Report assets generated")


if __name__ == "__main__":
    main()
