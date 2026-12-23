from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path

from src.config import ensure_directories, load_config, path_from_config, resolve_path


def install_kaggle_credentials(project_root: Path) -> Path | None:
    source = project_root / "kaggle.json"
    if not source.exists():
        return None
    target_dir = Path.home() / ".kaggle"
    target_dir.mkdir(mode=0o700, exist_ok=True)
    target = target_dir / "kaggle.json"
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    target.chmod(stat.S_IRUSR | stat.S_IWUSR)
    return target


def download_dataset(config_path: str = "configs/base.yaml") -> Path:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    raw_dir = path_from_config(cfg, "paths", "raw_dir")
    manifest_dir = path_from_config(cfg, "paths", "manifest_dir")
    dataset_id = cfg["project"]["dataset_id"]
    install_kaggle_credentials(resolve_path("."))

    error = ""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(dataset_id, path=str(raw_dir), unzip=True, quiet=False)
        returncode = 0
    except Exception as exc:
        returncode = 1
        error = repr(exc)
    log = {
        "dataset_id": dataset_id,
        "accessed_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "kaggle.api.KaggleApi.dataset_download_files",
        "returncode": returncode,
        "error": error,
        "raw_dir": str(raw_dir),
    }
    (manifest_dir / "download_provenance.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    if returncode != 0:
        raise RuntimeError(f"Kaggle download failed. See {manifest_dir / 'download_provenance.json'}")
    return raw_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    path = download_dataset(args.config)
    print(f"Downloaded dataset into {path}")


if __name__ == "__main__":
    main()
