from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.predict import predict_batch


def test_predict_rejects_missing_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path
    processed = project / "data" / "processed"
    models = project / "models" / "sklearn"
    processed.mkdir(parents=True)
    models.mkdir(parents=True)
    pipe = Pipeline([("scaler", StandardScaler())])
    train = pd.DataFrame({"f0": [0.0, 1.0], "f1": [0.0, 1.0]})
    pipe.fit(train)
    joblib.dump({"pipeline": pipe, "feature_columns": ["f0", "f1"]}, processed / "preprocessor.joblib")
    clf = DummyClassifier(strategy="prior")
    clf.fit(train, [0, 1])
    joblib.dump({"model": clf, "threshold": 0.5}, models / "dummy.joblib")
    monkeypatch.setattr("src.predict.PROJECT_ROOT", project)
    bad_input = tmp_path / "bad.csv"
    pd.DataFrame({"f0": [1.0]}).to_csv(bad_input, index=False)
    with pytest.raises(ValueError, match="missing required feature"):
        predict_batch(bad_input)
