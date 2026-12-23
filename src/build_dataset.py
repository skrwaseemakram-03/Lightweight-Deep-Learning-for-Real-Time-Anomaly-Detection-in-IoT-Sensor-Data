from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ensure_directories, load_config, path_from_config
from src.discover_files import discover

METADATA_COLUMNS = [
    "device",
    "botnet_family",
    "attack_category",
    "binary_label",
    "multiclass_label",
    "source_file",
    "record_order",
]


def validate_schema(frames: list[tuple[Path, list[str]]], expected_count: int) -> list[str]:
    reference = frames[0][1]
    if len(reference) != expected_count:
        raise ValueError(f"Expected {expected_count} feature columns, found {len(reference)} in {frames[0][0]}")
    for path, columns in frames[1:]:
        if columns != reference:
            raise ValueError(f"Schema mismatch in {path}; all source files must have identical ordered columns")
    return reference


def allocation_by_family(manifest: pd.DataFrame, sample_total_rows: int | None) -> dict[str, int | None]:
    if not sample_total_rows:
        return {family: None for family in manifest["family"].unique()}
    families = sorted(manifest["family"].unique())
    base = sample_total_rows // len(families)
    allocation = {family: base for family in families}
    for family in families[: sample_total_rows % len(families)]:
        allocation[family] += 1
    return allocation


def deterministic_sample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(len(df), size=n, replace=False))
    return df.iloc[chosen]


def build_dataset(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    manifest_dir = path_from_config(cfg, "paths", "manifest_dir")
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    seed = int(cfg["project"]["seed"])
    expected_count = int(cfg["dataset"]["feature_count"])

    manifest_path = manifest_dir / "provision_pt737e_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else discover(config_path)
    manifest = manifest.sort_values(["family", "attack_category", "path"]).reset_index(drop=True)

    schema_sources: list[tuple[Path, list[str]]] = []
    for _, row in manifest.iterrows():
        path = Path(row["path"])
        cols = list(pd.read_csv(path, nrows=0).columns)
        schema_sources.append((path, cols))
    feature_columns = validate_schema(schema_sources, expected_count)

    sample_total = cfg["dataset"].get("sample_total_rows")
    family_alloc = allocation_by_family(manifest, sample_total)
    frames: list[pd.DataFrame] = []
    sampling_rows: list[dict[str, object]] = []
    for family, family_manifest in manifest.groupby("family", sort=True):
        family_limit = family_alloc[family]
        available = int(family_manifest["row_count"].sum())
        family_target = min(family_limit, available) if family_limit else None
        for _, row in family_manifest.iterrows():
            path = Path(row["path"])
            raw_features = pd.read_csv(path)
            df = pd.concat(
                [raw_features, pd.DataFrame({"record_order": np.arange(len(raw_features), dtype=np.int64)})],
                axis=1,
            )
            if family_target is None:
                file_target = None
            else:
                proportion = len(df) / available if available else 0
                file_target = max(int(round(family_target * proportion)), int(cfg["dataset"]["min_rows_per_file"]))
                file_target = min(file_target, len(df))
            sampled = deterministic_sample(df, file_target, seed + len(frames)).reset_index(drop=True)
            metadata = pd.DataFrame(
                {
                    "device": row["device"],
                    "botnet_family": row["family"],
                    "attack_category": row["attack_category"],
                    "binary_label": int(row["binary_label"]),
                    "multiclass_label": int(row["multiclass_label"]),
                    "source_file": row["relative_path"],
                    "record_order": sampled["record_order"].to_numpy(dtype=np.int64),
                },
                index=sampled.index,
            )
            frames.append(pd.concat([sampled[feature_columns], metadata], axis=1))
            sampling_rows.append(
                {
                    "source_file": row["relative_path"],
                    "family": row["family"],
                    "attack_category": row["attack_category"],
                    "available_rows": len(df),
                    "sampled_rows": len(sampled),
                }
            )

    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(processed_dir / "provision_multiclass.parquet", index=False)
    combined.to_parquet(processed_dir / "provision_binary.parquet", index=False)
    pd.DataFrame(sampling_rows).to_csv(manifest_dir / "sampling_report.csv", index=False)
    (processed_dir / "label_mapping.json").write_text(
        json.dumps({"binary": {"benign": 0, "anomaly": 1}, "multiclass": {"benign": 0, "mirai": 1, "bashlite": 2}}, indent=2),
        encoding="utf-8",
    )
    return combined


def feature_columns_from_dataset(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in METADATA_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    df = build_dataset(args.config)
    print(f"Built dataset with {len(df):,} rows and {len(feature_columns_from_dataset(df))} features")


if __name__ == "__main__":
    main()
