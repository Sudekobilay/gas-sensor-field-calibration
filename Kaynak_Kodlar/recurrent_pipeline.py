"""Train and evaluate LSTM/GRU models over the shared L=6 D2 sequence data."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .data.d2_protocol import D2_FEATURE_COLUMNS, D2_TARGET
from .data.sequences import SequenceDataset
from .data.splitting import _metadata_timestamps
from .evaluation import EvaluationResult, _observation_ids, evaluate_predictions
from .models.gru import GRURegressor
from .models.lstm import LSTMRegressor
from .models.recurrent import RecurrentRegressor
from .sequence_pipeline import SequencePipelineResult
from .training.trainers import TorchTrainer, TrainingHistory

RECURRENT_WINDOW_LENGTH = 6
RECURRENT_OPTIMIZER = "adam"
RECURRENT_LEARNING_RATE = 0.001
RECURRENT_EPOCHS = 500
RECURRENT_BATCH_SIZE = 64
RECURRENT_SEED = 42
RECURRENT_PATIENCE = 30


@dataclass(frozen=True)
class RecurrentResult:
    """Fitted recurrent estimator and its common-test evaluation."""

    model: RecurrentRegressor
    evaluation: EvaluationResult


def _default_trainer() -> TorchTrainer:
    return TorchTrainer(
        optimizer=RECURRENT_OPTIMIZER,
        learning_rate=RECURRENT_LEARNING_RATE,
        epochs=RECURRENT_EPOCHS,
        batch_size=RECURRENT_BATCH_SIZE,
        seed=RECURRENT_SEED,
        patience=RECURRENT_PATIENCE,
    )


def _history_metadata(history: TrainingHistory) -> dict[str, object]:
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


def _sequence_for_length(
    result: SequencePipelineResult,
    partition_name: str,
) -> SequenceDataset:
    dataset = getattr(result, f"{partition_name}_sequences")[RECURRENT_WINDOW_LENGTH]
    if dataset.window_length != RECURRENT_WINDOW_LENGTH:
        raise ValueError("D2 recurrent models require a six-hour window")
    if tuple(dataset.feature_columns) != D2_FEATURE_COLUMNS:
        raise ValueError("Sequence input features do not match the ordered D2 schema")
    return dataset


def _fit_recurrent(
    result: SequencePipelineResult,
    model_type: type[RecurrentRegressor],
    *,
    experiment_id: str,
    trainer: TorchTrainer | None,
    target_unit: str,
) -> RecurrentResult:
    if not isinstance(result, SequencePipelineResult):
        raise TypeError("result must be a SequencePipelineResult")
    if result.timeline.target_column != D2_TARGET:
        raise ValueError(f"Recurrent D2 models require target {D2_TARGET!r}")
    active_trainer = _default_trainer() if trainer is None else trainer
    if not isinstance(active_trainer, TorchTrainer):
        raise TypeError("trainer must be a TorchTrainer or None")

    train_data = _sequence_for_length(result, "train")
    validation_data = _sequence_for_length(result, "validation")
    if not train_data.sample_count or not validation_data.sample_count:
        raise ValueError("Train and validation sequence datasets must be non-empty")

    model = model_type(active_trainer)
    started = perf_counter()
    model.fit(
        train_data.X,
        train_data.y,
        X_validation=validation_data.X,
        y_validation=validation_data.y,
    )
    training_time = perf_counter() - started

    # Test tensors are inspected only after model fitting and early stopping.
    test_data = _sequence_for_length(result, "test")
    positions = np.asarray(
        result.common_test.positions_by_length[RECURRENT_WINDOW_LENGTH],
        dtype=np.intp,
    )
    if positions.ndim != 1 or len(positions) != len(
        result.common_test.target_timestamps
    ):
        raise ValueError("L=6 common-test positions do not align with test metadata")
    if (positions < 0).any() or (positions >= test_data.sample_count).any():
        raise ValueError("L=6 common-test positions are outside the test dataset")
    if len(positions) > 1 and not np.all(np.diff(positions) > 0):
        raise ValueError("Common-test positions must preserve chronological order")

    test_timestamps = test_data.target_timestamps.take(positions)
    test_targets = test_data.y[positions]
    if not test_timestamps.equals(result.common_test.target_timestamps):
        raise ValueError("L=6 positions do not match common-test timestamps")
    if not np.array_equal(test_targets, result.common_test.y_true):
        raise ValueError("L=6 positions do not match common-test y_true")

    split_test_timestamps = _metadata_timestamps(result.split.test.metadata)
    split_positions_by_timestamp = {
        timestamp: position
        for position, timestamp in enumerate(split_test_timestamps)
    }
    try:
        common_split_positions = [
            split_positions_by_timestamp[timestamp]
            for timestamp in result.common_test.target_timestamps
        ]
    except KeyError as error:
        raise ValueError(
            "Common-test timestamps are absent from the sequence test partition"
        ) from error
    common_metadata = result.split.test.metadata.iloc[common_split_positions]
    metadata_values = {
        str(column): common_metadata.iloc[:, position].to_numpy(copy=True)
        for position, column in enumerate(common_metadata.columns)
    }
    expected_ids = tuple(
        _observation_ids(
            [
                result.split.test.X.index[position]
                for position in common_split_positions
            ],
            metadata_values,
            result.common_test.y_true.tolist(),
        )
    )
    if expected_ids != result.common_test.observation_ids:
        raise ValueError("L=6 positions do not match common-test observation IDs")
    predictions = model.predict(test_data.X[positions])

    history = model.history_
    if history is None:
        raise ValueError("Recurrent training did not produce TrainingHistory")
    split = result.split
    split_metadata = {
        "strategy": "chronological timestamp intervals",
        "train_end": split.train_end.isoformat(),
        "validation_end": split.validation_end.isoformat(),
        "embargo_hours": split.embargo_hours,
        "rows_before_split": split.rows_before_split,
        "excluded_rows": split.excluded_rows,
        "partitions": {
            name: {
                "start": getattr(split, name).start_timestamp.isoformat(),
                "end": getattr(split, name).end_timestamp.isoformat(),
                "timeline_rows": getattr(split, name).rows,
                "valid_target_rows": int(getattr(split, name).y.notna().sum()),
                "window_samples": _sequence_for_length(result, name).sample_count,
            }
            for name in ("train", "validation", "test")
        },
    }
    configuration: dict[str, object] = {
        "architecture": {
            "class": model.model_name,
            "input_size": len(D2_FEATURE_COLUMNS),
            "window_length": RECURRENT_WINDOW_LENGTH,
            "hidden_size": 32,
            "num_layers": 1,
            "bidirectional": False,
            "readout": "final timestep output",
            "output_size": 1,
        },
        "trainer": {
            "optimizer": active_trainer.optimizer,
            "learning_rate": active_trainer.learning_rate,
            "epochs": active_trainer.epochs,
            "batch_size": active_trainer.batch_size,
            "seed": active_trainer.seed,
            "patience": active_trainer.patience,
            "min_delta": active_trainer.min_delta,
        },
        "preprocessing": {
            "imputation_strategy": result.preprocessor.imputation_strategy,
            "scaling": result.preprocessor.scaling,
            "fit_partition": "target-valid train timestamps only",
        },
        "split": split_metadata,
        "training_history": _history_metadata(history),
    }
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
        target=D2_TARGET,
        model_name=model.model_name,
        feature_columns=D2_FEATURE_COLUMNS,
        experiment_id=experiment_id,
        input_type="sequence",
        window_length=RECURRENT_WINDOW_LENGTH,
        seed=active_trainer.seed,
        configuration=configuration,
        training_time=training_time,
        parameter_count=model.parameter_count_,
        experiment_type="primary",
        target_unit=target_unit,
        source_file=source_file,
    )
    return RecurrentResult(
        model=model,
        evaluation=replace(evaluation, history=history),
    )


def fit_window_lstm(
    result: SequencePipelineResult,
    *,
    experiment_id: str,
    trainer: TorchTrainer | None = None,
    target_unit: str = "µg/m³",
) -> RecurrentResult:
    """Fit an L=6 LSTM using train/validation and evaluate common test rows."""
    return _fit_recurrent(
        result,
        LSTMRegressor,
        experiment_id=experiment_id,
        trainer=trainer,
        target_unit=target_unit,
    )


def fit_window_gru(
    result: SequencePipelineResult,
    *,
    experiment_id: str,
    trainer: TorchTrainer | None = None,
    target_unit: str = "µg/m³",
) -> RecurrentResult:
    """Fit an L=6 GRU using train/validation and evaluate common test rows."""
    return _fit_recurrent(
        result,
        GRURegressor,
        experiment_id=experiment_id,
        trainer=trainer,
        target_unit=target_unit,
    )
