from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import ensure_directories, load_config, path_from_config


def ordered_block_split(df: pd.DataFrame, train_ratio: float, val_ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for _, group in df.sort_values(["source_file", "record_order"]).groupby("source_file", sort=False):
        idx = group.index.to_numpy()
        n = len(idx)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        train_idx.extend(idx[:train_end])
        val_idx.extend(idx[train_end:val_end])
        test_idx.extend(idx[val_end:])
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def validate_disjoint(*arrays: np.ndarray) -> None:
    sets = [set(a.tolist()) for a in arrays]
    for i, left in enumerate(sets):
        for j, right in enumerate(sets):
            if i < j and left.intersection(right):
                raise ValueError("Split leakage detected: indices overlap")


def split_dataset(config_path: str = "configs/base.yaml") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    manifest_dir = path_from_config(cfg, "paths", "manifest_dir")
    df = pd.read_parquet(processed_dir / "provision_multiclass.parquet")
    train_idx, val_idx, test_idx = ordered_block_split(df, float(cfg["splits"]["train"]), float(cfg["splits"]["validation"]))
    validate_disjoint(train_idx, val_idx, test_idx)
    np.save(processed_dir / "train_indices.npy", train_idx)
    np.save(processed_dir / "validation_indices.npy", val_idx)
    np.save(processed_dir / "test_indices.npy", test_idx)
    summary = []
    for name, idx in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
        part = df.loc[idx]
        counts = part.groupby(["botnet_family", "attack_category"]).size().reset_index(name="rows")
        counts.insert(0, "split", name)
        summary.append(counts)
    pd.concat(summary, ignore_index=True).to_csv(manifest_dir / "split_summary.csv", index=False)
    (manifest_dir / "leakage_check.txt").write_text("PASS: train, validation and test indices are disjoint.\n", encoding="utf-8")
    return train_idx, val_idx, test_idx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    splits = split_dataset(args.config)
    print({name: len(idx) for name, idx in zip(["train", "validation", "test"], splits)})


if __name__ == "__main__":
    main()
