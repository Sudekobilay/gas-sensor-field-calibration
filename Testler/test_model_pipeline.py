"""Integration of regressors with the existing preprocessing pipeline and metrics."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar import pipeline
from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.metrics.metrics import (
    calculate_r2,
    calculate_regression_metrics,
    calculate_relative_metrics,
)
from Kaynak_Kodlar.models import MLP, LinearRegression
from Kaynak_Kodlar.training import LeastSquaresTrainer, TorchTrainer


def _raw_frame() -> pd.DataFrame:
    rows = 8
    values: dict[str, object] = {
        "Date": ["01/01/2020"] * rows,
        "Time": [f"{hour:02d}:00:00" for hour in range(rows)],
    }
    values.update(
        {
            column: [float(row + 1) for row in range(rows)]
            for column in EXPECTED_COLUMNS[2:]
        }
    )
    values["CO(GT)"] = [
        2.0 * row + 1.0 for row in range(rows)
    ]
    values["PT08.S1(CO)"] = [float(row) for row in range(rows)]
    values["T"] = [float(row % 3) for row in range(rows)]
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


@pytest.fixture
def pipeline_result(monkeypatch: pytest.MonkeyPatch) -> pipeline.PipelineResult:
    raw = _raw_frame()
    before = raw.copy(deep=True)
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: raw)
    result = pipeline.run_pipeline(
        target_column="CO(GT)",
        feature_columns=["PT08.S1(CO)", "T"],
        train_end=datetime(2020, 1, 1, 4),
        validation_end=datetime(2020, 1, 1, 6),
        imputation_strategy="mean",
        scaling=None,
    )
    pd.testing.assert_frame_equal(raw, before)
    return result


class _RecordingLeastSquaresTrainer(LeastSquaresTrainer):
    def __init__(self) -> None:
        self.fit_X: np.ndarray | None = None
        self.fit_y: np.ndarray | None = None

    def fit(self, X, y, *, fit_intercept: bool, rcond: float | None):
        self.fit_X = X.copy()
        self.fit_y = y.copy()
        return super().fit(X, y, fit_intercept=fit_intercept, rcond=rcond)


class _RecordingTorchTrainer(TorchTrainer):
    def __init__(self) -> None:
        super().__init__(
            optimizer="adam",
            learning_rate=0.01,
            epochs=15,
            batch_size=2,
            seed=7,
        )
        self.fit_X: np.ndarray | None = None
        self.fit_y: np.ndarray | None = None
        self.validation_X: np.ndarray | None = None
        self.validation_y: np.ndarray | None = None

    def fit(
        self,
        X,
        y,
        *,
        network_factory,
        X_validation=None,
        y_validation=None,
    ):
        self.fit_X = X.copy()
        self.fit_y = y.copy()
        self.validation_X = (
            None if X_validation is None else X_validation.copy()
        )
        self.validation_y = (
            None if y_validation is None else y_validation.copy()
        )
        return super().fit(
            X,
            y,
            network_factory=network_factory,
            X_validation=X_validation,
            y_validation=y_validation,
        )


@pytest.mark.parametrize("model_kind", ["least_squares", "mlp"])
def test_models_fit_only_train_and_predict_validation_test_in_order(
    pipeline_result: pipeline.PipelineResult,
    model_kind: str,
) -> None:
    result = pipeline_result
    if model_kind == "least_squares":
        trainer = _RecordingLeastSquaresTrainer()
        model = LinearRegression(trainer=trainer)
    else:
        trainer = _RecordingTorchTrainer()
        model = MLP(trainer, hidden_layers=(6,))

    model.fit(result.X_train, result.y_train)
    np.testing.assert_array_equal(
        trainer.fit_X,
        result.X_train.to_numpy(dtype=np.float64),
    )
    np.testing.assert_array_equal(
        trainer.fit_y,
        result.y_train.to_numpy(dtype=np.float64),
    )

    for name in ("validation", "test"):
        X = getattr(result, f"X_{name}")
        y = getattr(result, f"y_{name}")
        predictions = model.predict(X)
        assert predictions.shape == (len(X),)
        assert len(predictions) == len(y)
        assert np.isfinite(predictions).all()
        metrics = calculate_regression_metrics(
            y.to_numpy(dtype=np.float64),
            predictions,
        )
        assert set(metrics) == {"mae", "mse", "rmse", "bias"}
        assert all(np.isfinite(value) for value in metrics.values())
        assert np.isfinite(
            calculate_r2(y.to_numpy(dtype=np.float64), predictions)
        )
        relative = calculate_relative_metrics(
            y.to_numpy(dtype=np.float64),
            predictions,
        )
        assert set(relative) == {"mre", "std_re", "mape"}
        assert all(np.isfinite(value) for value in relative.values())


def test_model_prediction_order_matches_pipeline_row_order(
    pipeline_result: pipeline.PipelineResult,
) -> None:
    result = pipeline_result
    model = LinearRegression().fit(result.X_train, result.y_train)
    actual = result.y_validation.to_numpy(dtype=np.float64)
    predictions = model.predict(result.X_validation)
    expected = (
        result.X_validation.to_numpy(dtype=np.float64) @ model.coef_
        + model.intercept_
    )

    np.testing.assert_array_equal(predictions, expected)
    assert len(actual) == len(predictions)
    assert result.y_validation.index.equals(result.X_validation.index)


def test_pipeline_validation_is_used_without_passing_test_to_trainer(
    pipeline_result: pipeline.PipelineResult,
) -> None:
    result = pipeline_result
    trainer = _RecordingTorchTrainer()
    model = MLP(trainer, hidden_layers=(5,))

    model.fit(
        result.X_train,
        result.y_train,
        X_validation=result.X_validation,
        y_validation=result.y_validation,
    )

    np.testing.assert_array_equal(
        trainer.fit_X,
        result.X_train.to_numpy(dtype=np.float64),
    )
    np.testing.assert_array_equal(
        trainer.fit_y,
        result.y_train.to_numpy(dtype=np.float64),
    )
    np.testing.assert_array_equal(
        trainer.validation_X,
        result.X_validation.to_numpy(dtype=np.float64),
    )
    np.testing.assert_array_equal(
        trainer.validation_y,
        result.y_validation.to_numpy(dtype=np.float64),
    )
    assert not np.array_equal(
        trainer.validation_X,
        result.X_test.to_numpy(dtype=np.float64),
    )
    assert model.history_ is not None
    assert len(model.history_.validation_losses) == model.history_.epochs_completed
    expected_imputer_statistics = result.split.train.X.mean(axis=0).to_numpy(
        dtype=np.float64
    )
    np.testing.assert_allclose(
        result.preprocessor.imputer_.statistics_,
        expected_imputer_statistics,
        rtol=1e-12,
        atol=1e-12,
    )
