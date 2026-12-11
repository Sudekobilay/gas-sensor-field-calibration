from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar import sequence_pipeline
from Kaynak_Kodlar.data.d2_protocol import D2_FEATURE_COLUMNS, D2_TARGET
from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.models.gru import GRURegressor
from Kaynak_Kodlar.models.lstm import LSTMRegressor
from Kaynak_Kodlar.recurrent_pipeline import fit_window_gru, fit_window_lstm
from Kaynak_Kodlar.sequence_pipeline import SequencePipelineResult
from Kaynak_Kodlar.training.trainers import TorchTrainer


def _trainer(seed: int = 42) -> TorchTrainer:
    return TorchTrainer(
        optimizer="adam",
        learning_rate=0.001,
        epochs=3,
        batch_size=8,
        seed=seed,
        patience=2,
    )


def _synthetic_source(rows: int = 220) -> pd.DataFrame:
    timestamps = [datetime(2020, 1, 1) + timedelta(hours=i) for i in range(rows)]
    values: dict[str, object] = {
        "Date": [stamp.strftime("%d/%m/%Y") for stamp in timestamps],
        "Time": [stamp.strftime("%H:%M:%S") for stamp in timestamps],
    }
    values.update(
        {
            column: [float(i + column_position * 100) for i in range(rows)]
            for column_position, column in enumerate(EXPECTED_COLUMNS[2:])
        }
    )
    values[D2_TARGET][25] = -200.0  # type: ignore[index]
    values[D2_TARGET][205] = -200.0  # type: ignore[index]
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


@pytest.fixture
def sequence_result(monkeypatch: pytest.MonkeyPatch) -> SequencePipelineResult:
    source = _synthetic_source()
    monkeypatch.setattr(
        sequence_pipeline,
        "load_dataset",
        lambda **_: source.copy(deep=True),
    )
    monkeypatch.setattr(
        sequence_pipeline,
        "dataset_source_metadata",
        lambda _: {"repository_relative_path": "synthetic.xlsx", "sha256": "a" * 64},
    )
    return sequence_pipeline.run_sequence_pipeline(
        train_end=pd.Timestamp("2020-01-03 02:00:00"),
        validation_end=pd.Timestamp("2020-01-06 00:00:00"),
        target_column=D2_TARGET,
        feature_columns=D2_FEATURE_COLUMNS,
        imputation_strategy="mean",
        embargo_hours=48,
        scaling="standard",
        fit_target_valid_only=True,
    )


@pytest.mark.parametrize("model_class", [LSTMRegressor, GRURegressor])
def test_recurrent_models_fit_validation_restore_and_predict_shape(
    model_class: type[LSTMRegressor] | type[GRURegressor],
) -> None:
    X = np.arange(24 * 6 * 6, dtype=np.float64).reshape(24, 6, 6) / 100.0
    y = np.linspace(0.0, 1.0, len(X), dtype=np.float64)
    X_validation = X[:8].copy()
    y_validation = y[:8].copy()
    model = model_class(_trainer()).fit(
        X,
        y,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    predictions = model.predict(X_validation)
    assert predictions.shape == (len(X_validation),)
    assert np.isfinite(predictions).all()
    assert model.history_.validation_losses
    assert model.history_.best_weights_restored is True
    assert model.parameter_count_ > 0


@pytest.mark.parametrize("model_class", [LSTMRegressor, GRURegressor])
def test_recurrent_models_are_reproducible_for_same_seed(
    model_class: type[LSTMRegressor] | type[GRURegressor],
) -> None:
    X = np.arange(16 * 6 * 6, dtype=np.float64).reshape(16, 6, 6) / 100.0
    y = np.linspace(0.1, 1.0, len(X), dtype=np.float64)
    X_validation = X[:5].copy()
    y_validation = y[:5].copy()
    first = model_class(_trainer(seed=7)).fit(
        X,
        y,
        X_validation=X_validation,
        y_validation=y_validation,
    )
    second = model_class(_trainer(seed=7)).fit(
        X,
        y,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    np.testing.assert_array_equal(
        first.predict(X_validation), second.predict(X_validation)
    )


@pytest.mark.parametrize(
    ("fit_function", "model_name"),
    [(fit_window_lstm, "LSTM"), (fit_window_gru, "GRU")],
)
def test_fit_window_recurrent_uses_safe_features_and_common_test_metadata(
    sequence_result: SequencePipelineResult,
    fit_function,
    model_name: str,
) -> None:
    result = fit_function(
        sequence_result,
        experiment_id=f"synthetic_{model_name.lower()}_l6",
        trainer=_trainer(),
    )
    evaluation = result.evaluation
    common = sequence_result.common_test

    assert sequence_result.train_sequences[6].X.shape[1:] == (6, 6)
    assert sequence_result.train_sequences[6].feature_columns == D2_FEATURE_COLUMNS
    assert evaluation.model_name == model_name
    assert evaluation.feature_columns == D2_FEATURE_COLUMNS
    assert evaluation.input_type == "sequence"
    assert evaluation.window_length == 6
    assert evaluation.seed == 42
    assert evaluation.parameter_count == result.model.parameter_count_
    assert evaluation.training_time is not None
    assert evaluation.configuration["target"]["unit"] == "µg/m³"
    assert evaluation.timestamp == tuple(common.target_timestamps)
    assert evaluation.observation_id == common.observation_ids
    np.testing.assert_array_equal(evaluation.y_true, common.y_true)
    supplied = evaluation.configuration["supplied_configuration"]
    assert supplied["architecture"]["input_size"] == 6
    assert supplied["architecture"]["hidden_size"] == 32
    assert supplied["architecture"]["num_layers"] == 1
    assert supplied["architecture"]["bidirectional"] is False
    assert supplied["trainer"]["optimizer"] == "adam"
    assert supplied["training_history"]["best_weights_restored"] is True
    assert supplied["preprocessing"]["fit_partition"] == (
        "target-valid train timestamps only"
    )
    assert evaluation.configuration["source_file"]["repository_relative_path"] == (
        "synthetic.xlsx"
    )
    assert evaluation.configuration["source_file"]["sha256"] == "a" * 64


def test_missing_target_hour_remains_in_a_valid_history_window(
    sequence_result: SequencePipelineResult,
) -> None:
    dataset = sequence_result.train_sequences[6]
    missing_target_time = pd.Timestamp("2020-01-02 01:00:00")
    sample_position = dataset.target_timestamps.get_loc(
        pd.Timestamp("2020-01-02 02:00:00")
    )

    assert pd.isna(sequence_result.timeline.y.loc[25])
    assert missing_target_time in dataset.window_timestamps[sample_position]
    assert dataset.X.shape[2] == len(D2_FEATURE_COLUMNS)


@pytest.mark.parametrize("model_class", [LSTMRegressor, GRURegressor])
def test_recurrent_models_reject_wrong_window_or_feature_shape(
    model_class: type[LSTMRegressor] | type[GRURegressor],
) -> None:
    model = model_class(_trainer())
    bad_X = np.zeros((4, 12, 6), dtype=np.float64)
    with pytest.raises(ValueError, match=r"shape \(N, 6, 6\)"):
        model.fit(bad_X, np.zeros(4, dtype=np.float64))
