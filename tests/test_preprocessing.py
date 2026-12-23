from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import replace_infinities_with_nan
from src.split_data import ordered_block_split, validate_disjoint


def test_replace_infinities_with_nan() -> None:
    df = pd.DataFrame({"f0": [1.0, np.inf, -np.inf], "label": [0, 1, 1]})
    out = replace_infinities_with_nan(df, ["f0"])
    assert out["f0"].isna().sum() == 2
    assert out["label"].tolist() == [0, 1, 1]


def test_ordered_block_split_keeps_source_order() -> None:
    df = pd.DataFrame(
        {
            "source_file": ["a"] * 10 + ["b"] * 10,
            "record_order": list(range(10)) * 2,
        }
    )
    train, val, test = ordered_block_split(df, 0.7, 0.15)
    validate_disjoint(train, val, test)
    assert len(train) == 14
    assert len(val) == 2
    assert len(test) == 4
