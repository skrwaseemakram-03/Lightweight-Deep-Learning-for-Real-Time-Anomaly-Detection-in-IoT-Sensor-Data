from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compare_models import compare_models
from src.train_baselines import train_baselines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    train_baselines(args.config)
    compare_models(args.config)
    print("Baseline experiments complete. Run TensorFlow model scripts separately after installing TensorFlow.")


if __name__ == "__main__":
    main()
