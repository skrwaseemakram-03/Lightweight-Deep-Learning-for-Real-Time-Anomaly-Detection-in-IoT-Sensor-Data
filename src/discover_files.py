from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from src.config import ensure_directories, load_config, path_from_config
from src.labels import infer_label, normalise_path_text


def is_device_file(path: Path, device_keywords: list[str]) -> bool:
    text = normalise_path_text(path)
    return all(keyword.lower() in text for keyword in device_keywords)


def matching_device_ids(raw_dir: Path, device_keywords: list[str]) -> set[str]:
    info_path = raw_dir / "device_info.csv"
    if not info_path.exists():
        return set()
    info = pd.read_csv(info_path)
    ids: set[str] = set()
    for _, row in info.iterrows():
        name = str(row.get("DeviceName", "")).lower().replace("_", " ")
        compact = name.replace(" ", "_")
        if all(keyword.lower() in name or keyword.lower() in compact for keyword in device_keywords):
            ids.add(str(row["DeviceID"]))
    return ids


def is_numbered_device_file(path: Path, device_ids: set[str]) -> bool:
    first_token = path.name.split(".", 1)[0]
    return first_token in device_ids


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_shape(path: Path) -> tuple[int, int]:
    rows = 0
    cols = 0
    for chunk in pd.read_csv(path, chunksize=100_000):
        rows += len(chunk)
        cols = len(chunk.columns)
    return rows, cols


def discover(config_path: str = "configs/base.yaml", compute_hash: bool = False) -> pd.DataFrame:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    raw_dir = path_from_config(cfg, "paths", "raw_dir")
    manifest_dir = path_from_config(cfg, "paths", "manifest_dir")
    keywords = cfg["project"]["device_keywords"]
    device_ids = matching_device_ids(raw_dir, keywords)
    rows: list[dict[str, object]] = []
    for csv_path in sorted(raw_dir.rglob("*.csv")):
        if csv_path.name in {"device_info.csv", "data_summary.csv"}:
            continue
        if not (is_device_file(csv_path, keywords) or is_numbered_device_file(csv_path, device_ids)):
            continue
        label = infer_label(csv_path)
        n_rows, n_cols = csv_shape(csv_path)
        rows.append(
            {
                "path": str(csv_path),
                "relative_path": str(csv_path.relative_to(raw_dir)),
                "device": "Provision PT-737E",
                "family": label.family,
                "attack_category": label.attack_category,
                "binary_label": label.binary_label,
                "multiclass_label": label.multiclass_label,
                "row_count": n_rows,
                "column_count": n_cols,
                "size_bytes": csv_path.stat().st_size,
                "sha256": sha256_file(csv_path) if compute_hash else "",
            }
        )
    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise FileNotFoundError(f"No Provision PT-737E CSV files found under {raw_dir}")
    manifest.to_csv(manifest_dir / "provision_pt737e_manifest.csv", index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--hash", action="store_true")
    args = parser.parse_args()
    manifest = discover(args.config, compute_hash=args.hash)
    print(manifest[["relative_path", "family", "attack_category", "row_count", "column_count"]])


if __name__ == "__main__":
    main()
