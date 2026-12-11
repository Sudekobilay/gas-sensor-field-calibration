"""Tests for flattening sequence windows into the existing MLP API."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.data.sequences import (
    SEQUENCE_FEATURE_COLUMNS,
    SEQUENCE_LENGTHS,
    SequenceDataPartition,
    create_sequences,
    prepare_sequence_timeline,
)
from Kaynak_Kodlar.models.mlp import MLP
from Kaynak_Kodlar.sequence_pipeline import run_sequence_pipeline
from Kaynak_Kodlar.training.trainers import TorchTrainer
from Kaynak_Kodlar.window_mlp import (
    WINDOW_MLP_ACTIVATION,
    WINDOW_MLP_BATCH_SIZE,
    WINDOW_MLP_EPOCHS,
    WINDOW_MLP_HIDDEN_LAYERS,
    WINDOW_MLP_LEARNING_RATE,
    WINDOW_MLP_OPTIMIZER,
    WINDOW_MLP_PATIENCE,
    WINDOW_MLP_SEED,
    fit_window_mlp,
    flatten_sequence_dataset,
)


def _frame(
    count: int,
    *,
    missing_targets: tuple[int, ...] = (),
) -> pd.DataFrame:
    timestamps = [datetime(2020, 1, 1) + timedelta(hours=i) for i in range(count)]
    values: dict[str, object] = {
        "Date": [stamp.strftime("%d/%m/%Y") for stamp in timestamps],
        "Time": [stamp.strftime("%H:%M:%S") for stamp in timestamps],
    }
    values.update(
        {
            column: [float(hour + position * 100) for hour in range(count)]
            for position, column in enumerate(EXPECTED_COLUMNS[2:])
        }
    )
    for row in missing_targets:
        values["C6H6(GT)"][row] = -200.0  # type: ignore[index]
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


def _partition(frame: pd.DataFrame) -> SequenceDataPartition:
    timeline = prepare_sequence_timeline(frame)
    return SequenceDataPartition(
        X=timeline.X,
        y=timeline.y,
        metadata=timeline.metadata,
    )


def _source(rows: int = 340) -> pd.DataFrame:
    frame = _frame(rows, missing_targets=(25, 205))
    frame.loc[4, "PT08.S1(CO)"] = -200.0
    frame.loc[25, "PT08.S1(CO)"] = 1000.0
    frame.loc[100, "PT08.S1(CO)"] = 100_000.0
    frame.loc[200, "PT08.S1(CO)"] = 200_000.0
    return frame


@pytest.fixture
def sequence_result(monkeypatch: pytest.MonkeyPatch):
    source = _source()
    monkeypatch.setattr(
        "Kaynak_Kodlar.sequence_pipeline.load_dataset",
        lambda **_: source,
    )
    return run_sequence_pipeline(
        train_end=pd.Timestamp("2020-01-03 02:00:00"),
        validation_end=pd.Timestamp("2020-01-08 00:00:00"),
        imputation_strategy="mean",
        embargo_hours=48,
        scaling="standard",
    )


@pytest.mark.parametrize("length", SEQUENCE_LENGTHS)
def test_flattened_shapes_offsets_and_time_major_feature_order(
    length: int,
) -> None:
    sequences = create_sequences(_partition(_frame(40)), length)

    flattened = flatten_sequence_dataset(sequences)

    expected_columns = [
        f"L{length}_t{offset:+d}__{feature}"
        for offset in range(-(length - 1), 1)
        for feature in SEQUENCE_FEATURE_COLUMNS
    ]
    assert flattened.shape == (sequences.sample_count, length * 6)
    assert flattened.columns.tolist() == expected_columns
    assert flattened.index.equals(sequences.target_timestamps)
    np.testing.assert_array_equal(
        flattened.to_numpy(),
        sequences.X.reshape(sequences.sample_count, length * 6),
    )
    assert flattened.columns[0] == f"L{length}_t-{length - 1}__PT08.S1(CO)"
    assert flattened.columns[-1] == f"L{length}_t+0__RH"


def test_flatten_uses_only_sensor_values_not_target_or_forbidden_columns() -> None:
    sequences = create_sequences(
        _partition(_frame(40)),
        6,
    )

    flattened = flatten_sequence_dataset(sequences)

    assert all(
        any(column.endswith(f"__{feature}") for column in flattened.columns)
        for feature in SEQUENCE_FEATURE_COLUMNS
    )
    forbidden = ("C6H6", "CO(GT)", "NMHC(GT)", "NOx(GT)", "NO2(GT)", "PT08.S2")
    assert not any(
        token in column for token in forbidden for column in flattened.columns
    )
    np.testing.assert_array_equal(
        flattened.to_numpy(),
        sequences.X.reshape(sequences.sample_count, 6 * len(SEQUENCE_FEATURE_COLUMNS)),
    )


def test_train_validation_and_test_flatten_to_the_same_order(sequence_result) -> None:
    for length in SEQUENCE_LENGTHS:
        flattened = [
            flatten_sequence_dataset(partitions[length])
            for partitions in (
                sequence_result.train_sequences,
                sequence_result.validation_sequences,
                sequence_result.test_sequences,
            )
        ]
        assert flattened[0].columns.equals(flattened[1].columns)
        assert flattened[0].columns.equals(flattened[2].columns)


@pytest.mark.parametrize("length", SEQUENCE_LENGTHS)
def test_fit_window_mlp_reuses_mlp_and_evaluates_common_test_only(
    sequence_result,
    length: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = TorchTrainer(
        optimizer="adam",
        learning_rate=0.001,
        epochs=3,
        batch_size=16,
        seed=42,
        patience=2,
    )
    fit_inputs: dict[str, np.ndarray] = {}
    original_fit = trainer.fit

    def record_fit(
        X: np.ndarray,
        y: np.ndarray,
        *,
        network_factory,
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
    ):
        fit_inputs["X"] = X.copy()
        fit_inputs["y"] = y.copy()
        assert X_validation is not None
        assert y_validation is not None
        fit_inputs["X_validation"] = X_validation.copy()
        fit_inputs["y_validation"] = y_validation.copy()
        return original_fit(
            X,
            y,
            network_factory=network_factory,
            X_validation=X_validation,
            y_validation=y_validation,
        )

    monkeypatch.setattr(trainer, "fit", record_fit)
    prediction_inputs: list[pd.DataFrame] = []
    original_predict = MLP.predict

    def record_predict(model: MLP, X: pd.DataFrame) -> np.ndarray:
        prediction_inputs.append(X.copy())
        return original_predict(model, X)

    monkeypatch.setattr(MLP, "predict", record_predict)

    run = fit_window_mlp(
        sequence_result,
        length,
        experiment_id=f"window_mlp_test_{length}",
        trainer=trainer,
    )

    train_sequences = sequence_result.train_sequences[length]
    validation_sequences = sequence_result.validation_sequences[length]
    np.testing.assert_array_equal(
        fit_inputs["X"],
        flatten_sequence_dataset(train_sequences).to_numpy(),
    )
    np.testing.assert_array_equal(fit_inputs["y"], train_sequences.y)
    np.testing.assert_array_equal(
        fit_inputs["X_validation"],
        flatten_sequence_dataset(validation_sequences).to_numpy(),
    )
    np.testing.assert_array_equal(fit_inputs["y_validation"], validation_sequences.y)

    common = sequence_result.common_test
    positions = common.positions_by_length[length]
    expected_test = flatten_sequence_dataset(
        sequence_result.test_sequences[length]
    ).iloc[list(positions)]
    assert len(prediction_inputs) == 1
    assert prediction_inputs[0].index.equals(expected_test.index)
    assert prediction_inputs[0].columns.equals(expected_test.columns)
    assert len(run.evaluation.predictions) == len(common.target_timestamps)
    assert run.evaluation.timestamp == tuple(common.target_timestamps)
    assert run.evaluation.observation_id == common.observation_ids
    np.testing.assert_array_equal(run.evaluation.y_true, common.y_true)
    assert run.model.hidden_layers == (32, 16)
    assert run.model.activation == "relu"
    assert run.evaluation.input_type == "sequence"
    assert run.evaluation.window_length == length
    assert run.evaluation.seed == trainer.seed
    assert run.evaluation.parameter_count > 0
    assert run.evaluation.training_time is not None
    assert run.evaluation.history is not None
    assert run.evaluation.history.best_weights_restored is True

    config = run.evaluation.configuration["supplied_configuration"]
    assert config["architecture"]["input_features"] == length * 6
    assert len(config["architecture"]["flattened_feature_columns"]) == length * 6
    assert config["preprocessing"] == {
        "imputation_strategy": "mean",
        "scaling": "standard",
        "fit_partition": "train",
    }
    assert config["split"]["embargo_hours"] == 48
    assert config["training_history"]["epochs_completed"] == 3
    assert run.evaluation.configuration["source_file"][
        "repository_relative_path"
    ] == sequence_result.source_relative_path
    assert run.evaluation.configuration["source_file"]["sha256"] == (
        sequence_result.source_sha256
    )
    assert run.evaluation.configuration["target"] == {
        "column": "C6H6(GT)",
        "unit": "µg/m³",
    }


def test_window_mlp_default_training_protocol_is_locked() -> None:
    assert WINDOW_MLP_HIDDEN_LAYERS == (32, 16)
    assert WINDOW_MLP_ACTIVATION == "relu"
    assert WINDOW_MLP_OPTIMIZER == "adam"
    assert WINDOW_MLP_LEARNING_RATE == 0.001
    assert WINDOW_MLP_EPOCHS == 500
    assert WINDOW_MLP_BATCH_SIZE == 64
    assert WINDOW_MLP_SEED == 42
    assert WINDOW_MLP_PATIENCE == 30
