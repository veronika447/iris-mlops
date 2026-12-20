import numpy as np
import pandas as pd
import pytest

from data import FEATURES
from modeling import build_pipeline, load_model, save_model


@pytest.fixture
def fitted_pipeline():
    X = pd.DataFrame(
        [[5.0, 3.4, 1.4, 0.2], [5.2, 3.6, 1.5, 0.3],
         [6.0, 2.8, 4.5, 1.3], [6.3, 2.9, 4.8, 1.5]],
        columns=FEATURES,
    )
    y = ["Iris-setosa", "Iris-setosa", "Iris-versicolor", "Iris-versicolor"]
    return build_pipeline().fit(X, y), X, y


def test_pipeline_scales_inputs_and_predicts_each_row(fitted_pipeline):
    model, X, y = fitted_pipeline

    scaled = model.named_steps["standardscaler"].transform(X)

    assert scaled.shape == X.shape
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_array_equal(model.predict(X), y)


def test_saved_pipeline_preserves_predictions(monkeypatch, tmp_path, fitted_pipeline):
    model, X, _ = fitted_pipeline
    path = tmp_path / "artifacts" / "model.pkl"
    monkeypatch.setenv("MODEL_PATH", str(path))

    assert save_model(model) == path
    restored = load_model()

    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
