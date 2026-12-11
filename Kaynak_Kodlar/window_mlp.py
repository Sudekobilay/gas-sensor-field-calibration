"""Windowed MLP adaptation over the existing sequence pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Sequence

import numpy as np
import pandas as pd

from .data.sequences import (
    SEQUENCE_FEATURE_COLUMNS,
    SEQUENCE_LENGTHS,
    SEQUENCE_TARGET,
    SequenceDataset,
)
from .evaluation import EvaluationResult, evaluate_predictions
from .models.mlp import MLP
from .sequence_pipeline import SequencePipelineResult
from .training.trainers import TorchTrainer

WINDOW_MLP_HIDDEN_LAYERS = (32, 16)
WINDOW_MLP_ACTIVATION = "relu"
WINDOW_MLP_OPTIMIZER = "adam"
WINDOW_MLP_LEARNING_RATE = 0.001
WINDOW_MLP_EPOCHS = 500
WINDOW_MLP_BATCH_SIZE = 64
WINDOW_MLP_SEED = 42
WINDOW_MLP_PATIENCE = 30


@dataclass(frozen=True)
class WindowMLPResult:
    """One fitted MLP and its common-test evaluation for a single window."""

    model: MLP
    evaluation: EvaluationResult


def flatten_sequence_dataset(dataset: SequenceDataset) -> pd.DataFrame:
    """Flatten ``(N, L, 6)`` windows oldest-to-current into named tabular rows.

    The C-order reshape preserves time-major order: all safe features for the
    oldest hour, then all safe features for each later hour through target
    time. The returned index is each sample's target timestamp. Target values
    are never read or included in the flattened feature matrix.
    """
    if not isinstance(dataset, SequenceDataset):
        raise TypeError("dataset must be a SequenceDataset")
    if tuple(dataset.feature_columns) != SEQUENCE_FEATURE_COLUMNS:
        raise ValueError("Sequence data must use the ordered safe feature list")

    length = dataset.window_length
    columns = [
        f"L{length}_t{offset:+d}__{feature}"
        for offset in range(-(length - 1), 1)
        for feature in SEQUENCE_FEATURE_COLUMNS
    ]
    values = np.array(
        dataset.X.reshape(dataset.sample_count, length * len(SEQUENCE_FEATURE_COLUMNS)),
        dtype=np.float64,
        copy=True,
    )
    return pd.DataFrame(
        values,
        index=dataset.target_timestamps.copy(),
        columns=columns,
    )


def _target_series(dataset: SequenceDataset) -> pd.Series:
    """Return targets indexed exactly like the flattened windows."""
    return pd.Series(
        dataset.y.copy(),
        index=dataset.target_timestamps.copy(),
        name=SEQUENCE_TARGET,
    )


def _default_trainer() -> TorchTrainer:
    """Create an independent trainer with the project's locked MLP settings."""
    return TorchTrainer(
        optimizer=WINDOW_MLP_OPTIMIZER,
        learning_rate=WINDOW_MLP_LEARNING_RATE,
        epochs=WINDOW_MLP_EPOCHS,
        batch_size=WINDOW_MLP_BATCH_SIZE,
        seed=WINDOW_MLP_SEED,
        patience=WINDOW_MLP_PATIENCE,
    )


def _training_history_metadata(model: MLP) -> dict[str, object]:
    history = model.history_
    if history is None:
        raise ValueError("Window MLP training must produce a TrainingHistory")
    return {
        "train_losses": list(history.train_losses),
        "validation_losses": list(history.validation_losses),
        "best_epoch": history.best_epoch,
        "epochs_completed": history.epochs_completed,
        "stopped_early": history.stopped_early,
        "best_weights_restored": history.best_weights_restored,
        "epoch_numbering": "1-based; loss index 0 is epoch 1",
        "loss_definition": "mean squared error",
    }


def _split_metadata(result: SequencePipelineResult, window_length: int) -> dict[str, object]:
    split = result.split
    partitions: dict[str, dict[str, object]] = {}
    for name, dataset in (
        ("train", result.train_sequences[window_length]),
        ("validation", result.validation_sequences[window_length]),
        ("test", result.test_sequences[window_length]),
    ):
        raw_partition = getattr(split, name)
        partitions[name] = {
            "start": raw_partition.start_timestamp.isoformat(),
            "end": raw_partition.end_timestamp.isoformat(),
            "timeline_rows": raw_partition.rows,
            "valid_target_rows": int(raw_partition.y.notna().sum()),
            "window_samples": dataset.sample_count,
        }
    return {
        "strategy": "chronological timestamp intervals",
        "train_end": split.train_end.isoformat(),
        "validation_end": split.validation_end.isoformat(),
        "embargo_hours": split.embargo_hours,
        "rows_before_split": split.rows_before_split,
        "excluded_rows": split.excluded_rows,
        "partitions": partitions,
    }


def fit_window_mlp(
    result: SequencePipelineResult,
    window_length: int,
    *,
    experiment_id: str,
    hidden_layers: Sequence[int] = WINDOW_MLP_HIDDEN_LAYERS,
    activation: str = WINDOW_MLP_ACTIVATION,
    trainer: TorchTrainer | None = None,
    target_unit: str = "µg/m³",
) -> WindowMLPResult:
    """Fit one independent Window MLP and evaluate only common test targets.

    Training consumes only the flattened train dataset. Validation is passed
    only to ``TorchTrainer`` for its validation-loss/early-stopping behavior.
    Test windows and targets are accessed only after fitting, and predictions
    are restricted to ``common_test.positions_by_length[window_length]``.
    """
    if not isinstance(result, SequencePipelineResult):
        raise TypeError("result must be a SequencePipelineResult")
    if window_length not in SEQUENCE_LENGTHS:
        raise ValueError(f"window_length must be one of {SEQUENCE_LENGTHS}")
    if result.timeline.target_column != SEQUENCE_TARGET:
        raise ValueError(f"Window MLP supports only {SEQUENCE_TARGET!r}")
    for partitions in (
        result.train_sequences,
        result.validation_sequences,
        result.test_sequences,
    ):
        if window_length not in partitions:
            raise ValueError(f"Sequence partition is missing length {window_length}")
    if trainer is not None and not isinstance(trainer, TorchTrainer):
        raise TypeError("trainer must be a TorchTrainer or None")
    active_trainer = _default_trainer() if trainer is None else trainer

    train_sequences = result.train_sequences[window_length]
    validation_sequences = result.validation_sequences[window_length]
    train_X = flatten_sequence_dataset(train_sequences)
    validation_X = flatten_sequence_dataset(validation_sequences)
    train_y = _target_series(train_sequences)
    validation_y = _target_series(validation_sequences)
    if not train_X.columns.equals(validation_X.columns):
        raise ValueError("Train and validation flattened feature orders differ")

    model = MLP(
        active_trainer,
        hidden_layers=hidden_layers,
        activation=activation,
    )
    training_started = perf_counter()
    model.fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=validation_y,
    )
    training_time = perf_counter() - training_started

    # Do not construct or inspect test tensors until fitting/early stopping ends.
    test_sequences = result.test_sequences[window_length]
    test_positions = np.asarray(
        result.common_test.positions_by_length[window_length], dtype=np.intp
    )
    if test_positions.ndim != 1 or len(test_positions) != len(
        result.common_test.target_timestamps
    ):
        raise ValueError("Common test positions do not align with common targets")
    if (test_positions < 0).any() or (test_positions >= test_sequences.sample_count).any():
        raise ValueError("Common test positions are outside the sequence dataset")
    test_X = flatten_sequence_dataset(test_sequences).iloc[test_positions]
    expected_timestamps = pd.DatetimeIndex(
        result.common_test.target_timestamps
    )
    if not test_X.index.equals(expected_timestamps):
        raise ValueError("Common test positions do not match common timestamps")
    if not np.array_equal(
        test_sequences.y[test_positions], result.common_test.y_true
    ):
        raise ValueError("Common test positions do not match common target values")
    predictions = model.predict(test_X)

    history = model.history_
    assert history is not None  # MLP requires history when validation is provided.
    trainer_configuration = {
        "optimizer": active_trainer.optimizer,
        "learning_rate": active_trainer.learning_rate,
        "epochs": active_trainer.epochs,
        "batch_size": active_trainer.batch_size,
        "seed": active_trainer.seed,
        "patience": active_trainer.patience,
        "min_delta": active_trainer.min_delta,
    }
    flattened_columns = train_X.columns.tolist()
    configuration = {
        "architecture": {
            "class": "MLP",
            "hidden_layers": list(model.hidden_layers),
            "activation": model.activation,
            "input_features": len(flattened_columns),
            "flattened_feature_columns": flattened_columns,
        },
        "flattening": {
            "order": "oldest hour to target hour; time-major",
            "within_hour_feature_order": list(SEQUENCE_FEATURE_COLUMNS),
            "column_format": "L{window_length}_t{signed_hour_offset}__{feature}",
            "target_hour_sensor_values_included": True,
            "target_values_included": False,
        },
        "trainer": trainer_configuration,
        "preprocessing": {
            "imputation_strategy": result.preprocessor.imputation_strategy,
            "scaling": result.preprocessor.scaling,
            "fit_partition": "train",
        },
        "split": _split_metadata(result, window_length),
        "training_history": _training_history_metadata(model),
    }
    parameter_count = sum(
        parameter.numel() for parameter in model.network_.parameters()
    )
    source_file = None
    if result.source_relative_path is not None or result.source_sha256 is not None:
        if result.source_relative_path is None or result.source_sha256 is None:
            raise ValueError("Sequence pipeline source path and hash must be paired")
        source_file = {
            "repository_relative_path": result.source_relative_path,
            "sha256": result.source_sha256,
        }

    evaluation = evaluate_predictions(
        result.common_test.y_true,
        predictions,
        timestamps=result.common_test.target_timestamps,
        observation_ids=result.common_test.observation_ids,
        target=result.timeline.target_column,
        model_name="MLP",
        feature_columns=SEQUENCE_FEATURE_COLUMNS,
        experiment_id=experiment_id,
        input_type="sequence",
        window_length=window_length,
        seed=active_trainer.seed,
        configuration=configuration,
        training_time=training_time,
        parameter_count=parameter_count,
        experiment_type="primary",
        target_unit=target_unit,
        source_file=source_file,
    )
    # Keep the typed history available to existing diagnostic-figure support;
    # the same history is also serialized in supplied_configuration above.
    evaluation = replace(evaluation, history=history)
    return WindowMLPResult(model=model, evaluation=evaluation)
