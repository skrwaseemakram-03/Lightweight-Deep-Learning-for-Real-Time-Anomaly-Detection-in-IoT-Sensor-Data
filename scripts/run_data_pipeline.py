from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.build_dataset import build_dataset
from src.dataset_audit import audit_dataset
from src.discover_files import discover
from src.exploratory_analysis import run_eda
from src.preprocess import preprocess_dataset
from src.split_data import split_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--hash", action="store_true")
    args = parser.parse_args()
    discover(args.config, compute_hash=args.hash)
    build_dataset(args.config)
    split_dataset(args.config)
    preprocess_dataset(args.config)
    audit_dataset(args.config)
    run_eda(args.config)
    print("Data pipeline complete")


if __name__ == "__main__":
    main()
