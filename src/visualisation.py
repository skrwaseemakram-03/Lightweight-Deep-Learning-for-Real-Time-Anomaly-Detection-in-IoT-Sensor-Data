from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_class_distribution(df: pd.DataFrame, output_path: str | Path) -> None:
    counts = df["botnet_family"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", ax=ax, color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set_xlabel("Traffic family")
    ax.set_ylabel("Rows")
    ax.set_title("Class distribution")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
