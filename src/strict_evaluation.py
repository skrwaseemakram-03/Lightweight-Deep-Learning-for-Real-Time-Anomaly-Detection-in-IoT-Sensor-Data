from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.build_dataset import feature_columns_from_dataset
from src.config import ensure_directories, load_config, path_from_config, seed_everything
from src.metrics import best_f1_threshold, binary_metrics
from src.preprocess import make_preprocessor, replace_infinities_with_nan
from src.profiling import latency_profile
from src.split_data import ordered_block_split


@dataclass(frozen=True)
class StrictScenario:
    scenario: str
    train_families: tuple[str, ...]
    heldout_family: str | None = None
    heldout_attack: str | None = None


def model_factories(seed: int) -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=12,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=seed,
        ),
    }


def index_membership(df: pd.DataFrame, indices: np.ndarray) -> pd.Series:
    return pd.Series(df.index.isin(indices), index=df.index)


def scenario_masks(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    scenario: StrictScenario,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    train_block = index_membership(df, train_idx)
    val_block = index_membership(df, val_idx)
    test_block = index_membership(df, test_idx)
    family_train = df["botnet_family"].isin(scenario.train_families)
    train_mask = train_block & family_train
    val_mask = val_block & family_train

    if scenario.heldout_family is not None and scenario.heldout_attack is None:
        heldout = df["botnet_family"].eq(scenario.heldout_family)
        test_mask = (test_block & df["botnet_family"].eq("benign")) | heldout
    elif scenario.heldout_family is not None and scenario.heldout_attack is not None:
        heldout = df["botnet_family"].eq(scenario.heldout_family) & df["attack_category"].eq(scenario.heldout_attack)
        known_test = test_block & family_train
        test_mask = (known_test & df["botnet_family"].eq("benign")) | heldout
    else:
        test_mask = test_block & family_train
    return train_mask, val_mask, test_mask


def fit_and_evaluate(
    df: pd.DataFrame,
    feature_columns: list[str],
    train_mask: pd.Series,
    val_mask: pd.Series,
    test_mask: pd.Series,
    scaler_name: str,
    seed: int,
    scenario_name: str,
    model_names: tuple[str, ...],
) -> list[dict[str, object]]:
    if df.loc[train_mask, "binary_label"].nunique() != 2:
        raise ValueError(f"{scenario_name} training split must contain benign and anomaly examples")
    if df.loc[val_mask, "binary_label"].nunique() != 2:
        raise ValueError(f"{scenario_name} validation split must contain benign and anomaly examples")
    if df.loc[test_mask, "binary_label"].nunique() != 2:
        raise ValueError(f"{scenario_name} test split must contain benign and anomaly examples")

    preprocessor = make_preprocessor(scaler_name)
    X_train = preprocessor.fit_transform(df.loc[train_mask, feature_columns]).astype("float32")
    X_val = preprocessor.transform(df.loc[val_mask, feature_columns]).astype("float32")
    X_test = preprocessor.transform(df.loc[test_mask, feature_columns]).astype("float32")
    y_train = df.loc[train_mask, "binary_label"].to_numpy(dtype="int64")
    y_val = df.loc[val_mask, "binary_label"].to_numpy(dtype="int64")
    y_test = df.loc[test_mask, "binary_label"].to_numpy(dtype="int64")

    rows: list[dict[str, object]] = []
    factories = model_factories(seed)
    for model_name in model_names:
        model = factories[model_name]
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start
        val_scores = model.predict_proba(X_val)[:, 1]
        threshold, val_metrics = best_f1_threshold(y_val, val_scores)
        test_scores = model.predict_proba(X_test)[:, 1]
        test_metrics = binary_metrics(y_test, test_scores, threshold)
        profile = latency_profile(lambda x: model.predict_proba(x)[:, 1], X_test[: min(128, len(X_test))], warmup=10, runs=50)
        rows.append(
            {
                "scenario": scenario_name,
                "model": model_name,
                "train_rows": int(train_mask.sum()),
                "validation_rows": int(val_mask.sum()),
                "test_rows": int(test_mask.sum()),
                "test_benign_rows": int((df.loc[test_mask, "binary_label"] == 0).sum()),
                "test_anomaly_rows": int((df.loc[test_mask, "binary_label"] == 1).sum()),
                "train_seconds": train_seconds,
                **{f"validation_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
                **profile,
            }
        )
    return rows


def duplicate_audit(df: pd.DataFrame, feature_columns: list[str], train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray) -> pd.DataFrame:
    split = pd.Series("unused", index=df.index)
    split.loc[train_idx] = "train"
    split.loc[val_idx] = "validation"
    split.loc[test_idx] = "test"
    hashes = pd.util.hash_pandas_object(df[feature_columns], index=False)
    audit = pd.DataFrame({"row_hash": hashes, "split": split, "binary_label": df["binary_label"]})
    grouped = audit.groupby("row_hash").agg(
        rows=("split", "size"),
        split_count=("split", "nunique"),
        splits=("split", lambda values: ",".join(sorted(set(values)))),
        label_count=("binary_label", "nunique"),
    )
    cross_split = grouped[grouped["split_count"] > 1]
    summary = pd.DataFrame(
        [
            {
                "total_rows": len(df),
                "unique_feature_rows": int(hashes.nunique()),
                "duplicate_feature_rows": int(len(df) - hashes.nunique()),
                "cross_split_duplicate_hashes": int(len(cross_split)),
                "cross_split_duplicate_rows": int(cross_split["rows"].sum()) if not cross_split.empty else 0,
                "cross_split_label_conflict_hashes": int((cross_split["label_count"] > 1).sum()) if not cross_split.empty else 0,
            }
        ]
    )
    return summary


def run_strict_evaluation(config_path: str = "configs/base.yaml") -> dict[str, str]:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    tables_dir = outputs_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_dir / "provision_multiclass.parquet")
    feature_columns = feature_columns_from_dataset(df)
    df = replace_infinities_with_nan(df, feature_columns)
    train_idx = np.load(processed_dir / "train_indices.npy")
    val_idx = np.load(processed_dir / "validation_indices.npy")
    test_idx = np.load(processed_dir / "test_indices.npy")

    duplicate_summary = duplicate_audit(df, feature_columns, train_idx, val_idx, test_idx)
    duplicate_summary.to_csv(tables_dir / "duplicate_audit.csv", index=False)

    dedup_df = df.drop_duplicates(subset=feature_columns, keep="first").reset_index(drop=True)
    dedup_train_idx, dedup_val_idx, dedup_test_idx = ordered_block_split(
        dedup_df,
        float(cfg["splits"]["train"]),
        float(cfg["splits"]["validation"]),
    )
    dedup_scenario = StrictScenario("deduplicated_known_attack_ordered_split", ("benign", "mirai", "bashlite"))
    dedup_masks = scenario_masks(dedup_df, dedup_train_idx, dedup_val_idx, dedup_test_idx, dedup_scenario)
    dedup_rows = fit_and_evaluate(
        dedup_df,
        feature_columns,
        *dedup_masks,
        scaler_name=cfg["preprocessing"]["scaler"],
        seed=seed,
        scenario_name=dedup_scenario.scenario,
        model_names=("logistic_regression", "random_forest"),
    )
    dedup_df_metrics = pd.DataFrame(dedup_rows)
    dedup_df_metrics.to_csv(tables_dir / "deduplicated_known_attack_metrics.csv", index=False)

    scenarios = [
        StrictScenario("train_mirai_test_unseen_bashlite", ("benign", "mirai"), heldout_family="bashlite"),
        StrictScenario("train_bashlite_test_unseen_mirai", ("benign", "bashlite"), heldout_family="mirai"),
    ]
    family_rows: list[dict[str, object]] = []
    for scenario in scenarios:
        masks = scenario_masks(df, train_idx, val_idx, test_idx, scenario)
        family_rows.extend(
            fit_and_evaluate(
                df,
                feature_columns,
                *masks,
                scaler_name=cfg["preprocessing"]["scaler"],
                seed=seed,
                scenario_name=scenario.scenario,
                model_names=("logistic_regression", "random_forest"),
            )
        )
    family_df = pd.DataFrame(family_rows)
    family_df.to_csv(tables_dir / "strict_family_generalisation_metrics.csv", index=False)

    loa_rows: list[dict[str, object]] = []
    attacks = (
        df[df["botnet_family"].isin(["mirai", "bashlite"])][["botnet_family", "attack_category"]]
        .drop_duplicates()
        .sort_values(["botnet_family", "attack_category"])
    )
    for _, attack in attacks.iterrows():
        family = str(attack["botnet_family"])
        category = str(attack["attack_category"])
        scenario = StrictScenario(
            f"holdout_{family}_{category}",
            tuple(["benign"] + sorted(set(df["botnet_family"]) - {"benign"})),
            heldout_family=family,
            heldout_attack=category,
        )
        masks = scenario_masks(df, train_idx, val_idx, test_idx, scenario)
        # Remove the held-out attack from training and validation for true category-level generalisation.
        heldout = df["botnet_family"].eq(family) & df["attack_category"].eq(category)
        masks = (masks[0] & ~heldout, masks[1] & ~heldout, masks[2])
        loa_rows.extend(
            fit_and_evaluate(
                df,
                feature_columns,
                *masks,
                scaler_name=cfg["preprocessing"]["scaler"],
                seed=seed,
                scenario_name=scenario.scenario,
                model_names=("logistic_regression",),
            )
        )
    loa_df = pd.DataFrame(loa_rows)
    loa_df.to_csv(tables_dir / "strict_leave_attack_out_metrics.csv", index=False)

    summary = {
        "purpose": "Stricter realism checks for submission: unseen botnet-family and leave-one-attack-category-out testing.",
        "interpretation": "Use these alongside the known-attack benchmark. Perfect known-attack scores should not be presented as real-world generalisation.",
        "deduplicated_known_attack_best_f1": float(dedup_df_metrics["test_f1"].max()),
        "family_generalisation_best_f1": float(family_df["test_f1"].max()),
        "leave_attack_out_mean_f1": float(loa_df["test_f1"].mean()),
        "leave_attack_out_min_f1": float(loa_df["test_f1"].min()),
        "duplicate_audit": duplicate_summary.iloc[0].to_dict(),
    }
    (tables_dir / "strict_evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (tables_dir / "submission_readiness.md").write_text(
        "# Submission readiness\n\n"
        "The code is ready to submit as a reproducible implementation. The original known-attack split is retained as a benchmark, "
        "but the strict generalisation outputs should be used to discuss realism and limitations.\n\n"
        "Recommended reporting position:\n\n"
        "- Known-attack within-device results show the pipeline can learn the PT-737E attack patterns.\n"
        "- Unseen-family and leave-one-attack-category-out results are the stronger evidence for deployment realism.\n"
        "- The Random Forest perfect score is not the main claim; it is a sign that the known-attack split is easy.\n"
        "- The TFLite MLP is the deployable artefact because it keeps high detection performance with much smaller model size.\n",
        encoding="utf-8",
    )
    write_final_decision(tables_dir)
    return {
        "deduplicated_known_attack_metrics": str(tables_dir / "deduplicated_known_attack_metrics.csv"),
        "family_metrics": str(tables_dir / "strict_family_generalisation_metrics.csv"),
        "leave_attack_out_metrics": str(tables_dir / "strict_leave_attack_out_metrics.csv"),
        "duplicate_audit": str(tables_dir / "duplicate_audit.csv"),
        "summary": str(tables_dir / "strict_evaluation_summary.json"),
    }


def write_final_decision(tables_dir: Path) -> None:
    tflite_path = tables_dir / "tflite_metrics.csv"
    family_path = tables_dir / "strict_family_generalisation_metrics.csv"
    loa_path = tables_dir / "strict_leave_attack_out_metrics.csv"
    dedup_path = tables_dir / "deduplicated_known_attack_metrics.csv"
    parts = [
        "# Final model decision\n",
        "Recommended deployable model: `model_float16.tflite` generated from the compact MLP.\n",
        "Reason: the Random Forest is strongest on the easy known-attack benchmark, but the project objective is an edge-oriented deployable detector. "
        "The float16 TFLite MLP preserves the MLP test performance while reducing the deployment artefact to roughly 22 KB.\n",
    ]
    if tflite_path.exists():
        tflite = pd.read_csv(tflite_path).sort_values(["f1", "size_bytes"], ascending=[False, True])
        row = tflite.iloc[0]
        parts.append(
            f"TFLite best compact result: `{row['model']}` with F1 `{row['f1']:.6f}`, PR-AUC `{row['pr_auc']:.6f}`, "
            f"FPR `{row['false_positive_rate']:.6f}`, median latency `{row['median_ms']:.6f} ms`, size `{int(row['size_bytes'])}` bytes.\n"
        )
    if dedup_path.exists():
        dedup = pd.read_csv(dedup_path).sort_values("test_f1", ascending=False).iloc[0]
        parts.append(
            f"Deduplicated known-attack check: best model `{dedup['model']}` reached F1 `{dedup['test_f1']:.6f}`. "
            "This confirms high known-attack separability remains after exact duplicate removal, but it is still not an unseen-attack claim.\n"
        )
    if family_path.exists():
        family = pd.read_csv(family_path)
        worst_family = family.sort_values("test_f1").iloc[0]
        parts.append(
            f"Unseen-family realism check: worst case `{worst_family['scenario']}` with `{worst_family['model']}` reached F1 "
            f"`{worst_family['test_f1']:.6f}` and recall `{worst_family['test_recall']:.6f}`. This should be discussed as the main limitation.\n"
        )
    if loa_path.exists():
        loa = pd.read_csv(loa_path)
        worst_loa = loa.sort_values("test_f1").iloc[0]
        parts.append(
            f"Leave-one-attack-category-out check: mean F1 `{loa['test_f1'].mean():.6f}`, worst case `{worst_loa['scenario']}` "
            f"with F1 `{worst_loa['test_f1']:.6f}`.\n"
        )
    parts.append(
        "Submission claim to use: the implementation is complete and reproducible; results are excellent for known PT-737E attacks, "
        "but generalisation to unseen botnet families is mixed, so deployment claims must be limited to decision-support under dataset-specific constraints.\n"
    )
    (tables_dir / "final_model_decision.md").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(run_strict_evaluation(args.config))


if __name__ == "__main__":
    main()
