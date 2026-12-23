from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.build_dataset import feature_columns_from_dataset
from src.config import ensure_directories, load_config, path_from_config


COLORS = {
    "benign": "#4c78a8",
    "mirai": "#f58518",
    "bashlite": "#54a24b",
    "logistic_regression": "#4c78a8",
    "random_forest": "#54a24b",
    "mlp": "#e45756",
    "cnn1d": "#72b7b2",
    "autoencoder": "#b279a2",
}


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure_01_raw_source_counts(manifest: pd.DataFrame, output: Path) -> str:
    labels = manifest["family"] + " / " + manifest["attack_category"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(labels, manifest["row_count"], color=[COLORS.get(f, "#777777") for f in manifest["family"]])
    ax.set_xlabel("Rows in raw source file")
    ax.set_ylabel("Traffic source")
    ax.set_title("Provision PT-737E raw source-file composition")
    ax.invert_yaxis()
    save(fig, output)
    return "Raw row counts for every Provision PT-737E source file used to build the experiment dataset."


def figure_02_sampled_class_distribution(df: pd.DataFrame, output: Path) -> str:
    counts = df["botnet_family"].value_counts().reindex(["benign", "mirai", "bashlite"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(counts.index, counts.values, color=[COLORS[k] for k in counts.index])
    ax.set_xlabel("Class")
    ax.set_ylabel("Rows")
    ax.set_title("Sampled dataset class distribution")
    for i, value in enumerate(counts.values):
        ax.text(i, value, f"{int(value):,}", ha="center", va="bottom", fontsize=9)
    save(fig, output)
    return "Class balance after deterministic development sampling."


def figure_03_split_distribution(split_summary: pd.DataFrame, output: Path) -> str:
    grouped = split_summary.groupby(["split", "botnet_family"])["rows"].sum().unstack(fill_value=0)
    grouped = grouped.reindex(["train", "validation", "test"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bottom = np.zeros(len(grouped))
    for family in ["benign", "mirai", "bashlite"]:
        values = grouped.get(family, pd.Series(0, index=grouped.index)).to_numpy()
        ax.bar(grouped.index, values, bottom=bottom, label=family, color=COLORS[family])
        bottom += values
    ax.set_xlabel("Split")
    ax.set_ylabel("Rows")
    ax.set_title("Ordered split composition by traffic family")
    ax.legend(frameon=False)
    save(fig, output)
    return "Training, validation and test split composition after ordered per-source-file splitting."


def figure_04_feature_distributions(df: pd.DataFrame, feature_rankings: pd.DataFrame, output: Path) -> str:
    features = feature_rankings["feature"].head(3).tolist()
    fig, axes = plt.subplots(len(features), 1, figsize=(8, 8), sharey=False)
    rng = np.random.default_rng(42)
    sample_idx = np.concatenate(
        [
            rng.choice(group.index.to_numpy(), size=min(3000, len(group)), replace=False)
            for _, group in df.groupby("botnet_family")
        ]
    )
    sample = df.loc[sample_idx]
    for ax, feature in zip(axes, features):
        for family in ["benign", "mirai", "bashlite"]:
            values = sample.loc[sample["botnet_family"] == family, feature].replace([np.inf, -np.inf], np.nan).dropna()
            lo, hi = values.quantile([0.01, 0.99])
            values = values[(values >= lo) & (values <= hi)]
            ax.hist(values, bins=40, density=True, alpha=0.35, label=family, color=COLORS[family])
        ax.set_title(feature)
        ax.set_ylabel("Density")
    axes[-1].set_xlabel("Feature value, clipped to 1st-99th percentile per class")
    axes[0].legend(frameon=False, ncol=3)
    save(fig, output)
    return "Distributions of the three highest-ranked features, showing why the known-attack task is highly separable."


def figure_05_correlation_heatmap(df: pd.DataFrame, feature_columns: list[str], output: Path) -> str:
    variances = df[feature_columns].var(numeric_only=True).sort_values(ascending=False)
    features = variances.head(20).index.tolist()
    sample = df[features].sample(n=min(12000, len(df)), random_state=42)
    corr = sample.corr().to_numpy()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=90, fontsize=6)
    ax.set_yticklabels(features, fontsize=6)
    ax.set_title("Correlation heatmap of high-variance features")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson correlation")
    save(fig, output)
    return "Correlation structure among the 20 highest-variance features in the sampled dataset."


def figure_06_pca_projection(df: pd.DataFrame, feature_columns: list[str], output: Path) -> str:
    rng = np.random.default_rng(42)
    indices = []
    for _, group in df.groupby("botnet_family"):
        indices.extend(rng.choice(group.index.to_numpy(), size=min(1500, len(group)), replace=False))
    sample = df.loc[indices].copy()
    X = sample[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(sample[feature_columns].median())
    X_scaled = StandardScaler().fit_transform(X)
    coords = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for family in ["benign", "mirai", "bashlite"]:
        mask = sample["botnet_family"].eq(family).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.45, label=family, color=COLORS[family])
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("PCA projection for visual class separation")
    ax.legend(frameon=False)
    save(fig, output)
    return "PCA projection for visual exploration only; it is not used as performance evidence."


def figure_07_training_curves(tables_dir: Path, output: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, color in [("mlp", COLORS["mlp"]), ("cnn1d", COLORS["cnn1d"])]:
        path = tables_dir / f"{name}_history.csv"
        if path.exists():
            history = pd.read_csv(path)
            axes[0].plot(history.index + 1, history["loss"], label=f"{name} train", color=color, linestyle="-")
            axes[0].plot(history.index + 1, history["val_loss"], label=f"{name} validation", color=color, linestyle="--")
            if "val_pr_auc" in history:
                axes[1].plot(history.index + 1, history["val_pr_auc"], label=name, color=color)
    ae_path = tables_dir / "autoencoder_history.csv"
    if ae_path.exists():
        history = pd.read_csv(ae_path)
        axes[0].plot(history.index + 1, history["loss"], label="autoencoder train", color=COLORS["autoencoder"], linestyle="-")
        axes[0].plot(history.index + 1, history["val_loss"], label="autoencoder validation", color=COLORS["autoencoder"], linestyle="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training and validation loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation PR-AUC")
    axes[1].set_title("Classifier validation PR-AUC")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    save(fig, output)
    return "Training curves for the compact neural models."


def figure_08_model_comparison(tables_dir: Path, output: Path) -> str:
    selection = pd.read_csv(tables_dir / "model_selection_matrix.csv")
    selection = selection[["model", "selection_f1", "selection_false_positive_rate"]].copy()
    selection = selection.sort_values("selection_f1", ascending=True)
    y = np.arange(len(selection))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    axes[0].barh(y, selection["selection_f1"], color=[COLORS.get(m, "#777777") for m in selection["model"]])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(selection["model"])
    axes[0].set_xlabel("F1-score")
    axes[0].set_title("Known-attack F1")
    axes[0].set_xlim(max(0.95, selection["selection_f1"].min() - 0.01), 1.001)
    axes[1].barh(y, selection["selection_false_positive_rate"], color=[COLORS.get(m, "#777777") for m in selection["model"]])
    axes[1].set_xlabel("False-positive rate")
    axes[1].set_title("Known-attack FPR")
    save(fig, output)
    return "Known-attack model comparison using the standard ordered split."


def figure_09_realism_and_tflite(tables_dir: Path, output: Path) -> str:
    family = pd.read_csv(tables_dir / "strict_family_generalisation_metrics.csv")
    leave = pd.read_csv(tables_dir / "strict_leave_attack_out_metrics.csv")
    tflite = pd.read_csv(tables_dir / "tflite_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    strict = pd.concat(
        [
            family.assign(short_label=family["scenario"].str.replace("train_", "", regex=False).str.replace("_test_unseen_", " -> ", regex=False)),
            leave.assign(short_label=leave["scenario"].str.replace("holdout_", "", regex=False)),
        ],
        ignore_index=True,
    )
    strict = strict.sort_values("test_f1")
    colors = ["#e45756" if value < 0.9 else "#4c78a8" for value in strict["test_f1"]]
    axes[0].barh(strict["short_label"], strict["test_f1"], color=colors)
    axes[0].axvline(0.9, color="#333333", linewidth=1, linestyle="--")
    axes[0].set_xlabel("F1-score")
    axes[0].set_title("Strict generalisation checks")
    axes[0].tick_params(axis="y", labelsize=7)

    axes[1].scatter(tflite["size_bytes"] / 1024, tflite["f1"], s=90, color="#54a24b")
    for _, row in tflite.iterrows():
        axes[1].annotate(row["model"].replace("model_", "").replace(".tflite", ""), (row["size_bytes"] / 1024, row["f1"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[1].set_xlabel("TFLite size (KB)")
    axes[1].set_ylabel("F1-score")
    axes[1].set_title("TFLite compression trade-off")
    axes[1].set_ylim(min(0.999, tflite["f1"].min() - 0.0002), 1.00005)
    save(fig, output)
    return "Strict generalisation results beside the final TFLite compression trade-off."


def generate_report_plots(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    processed_dir = path_from_config(cfg, "paths", "processed_dir")
    manifest_dir = path_from_config(cfg, "paths", "manifest_dir")
    outputs_dir = path_from_config(cfg, "paths", "outputs_dir")
    figures_dir = outputs_dir / "figures"
    tables_dir = outputs_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_dir / "provision_multiclass.parquet")
    feature_columns = feature_columns_from_dataset(df)
    manifest = pd.read_csv(manifest_dir / "provision_pt737e_manifest.csv")
    split_summary = pd.read_csv(manifest_dir / "split_summary.csv")
    feature_rankings = pd.read_csv(tables_dir / "feature_rankings.csv")

    figure_specs = [
        ("Figure 1", "report_01_raw_source_counts.png", figure_01_raw_source_counts(manifest, figures_dir / "report_01_raw_source_counts.png")),
        ("Figure 2", "report_02_sampled_class_distribution.png", figure_02_sampled_class_distribution(df, figures_dir / "report_02_sampled_class_distribution.png")),
        ("Figure 3", "report_03_split_distribution.png", figure_03_split_distribution(split_summary, figures_dir / "report_03_split_distribution.png")),
        ("Figure 4", "report_04_top_feature_distributions.png", figure_04_feature_distributions(df, feature_rankings, figures_dir / "report_04_top_feature_distributions.png")),
        ("Figure 5", "report_05_correlation_heatmap.png", figure_05_correlation_heatmap(df, feature_columns, figures_dir / "report_05_correlation_heatmap.png")),
        ("Figure 6", "report_06_pca_projection.png", figure_06_pca_projection(df, feature_columns, figures_dir / "report_06_pca_projection.png")),
        ("Figure 7", "report_07_training_curves.png", figure_07_training_curves(tables_dir, figures_dir / "report_07_training_curves.png")),
        ("Figure 8", "report_08_known_attack_model_comparison.png", figure_08_model_comparison(tables_dir, figures_dir / "report_08_known_attack_model_comparison.png")),
        ("Figure 9", "report_09_realism_and_tflite_tradeoff.png", figure_09_realism_and_tflite(tables_dir, figures_dir / "report_09_realism_and_tflite_tradeoff.png")),
    ]
    manifest_rows = [
        {"figure": figure_id, "file": str(figures_dir / filename), "caption": caption}
        for figure_id, filename, caption in figure_specs
    ]
    figure_manifest = pd.DataFrame(manifest_rows)
    figure_manifest.to_csv(tables_dir / "report_figures_manifest.csv", index=False)
    (tables_dir / "report_figures_manifest.json").write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
    return figure_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    print(generate_report_plots(args.config).to_string(index=False))


if __name__ == "__main__":
    main()
