"""Test-set evaluation, diagnostics, and compact experiment artifact export."""

import json
import platform
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import matplotlib
import numpy as np
import pandas as pd
import sklearn
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import pipeline
from .data.splitting import _metadata_timestamps
from .metrics.metrics import (
    _validate_inputs,
    calculate_r2,
    calculate_regression_metrics,
    calculate_relative_metrics,
    calculate_spearman,
)
from .models import MLP, BaseRegressor, LinearRegression, RBFRegressor
from .models.rbf import KMEANS_ALGORITHM, KMEANS_N_INIT
from .training.trainers import TrainingHistory

UNDEFINED_METRIC = "undefined"
_METRIC_NAMES = (
    "mae",
    "mse",
    "rmse",
    "bias",
    "r2",
    "mre",
    "std_re",
    "mape",
    "spearman",
)
_TARGET_UNITS = {"C6H6(GT)": "µg/m³"}


def _resolved_target_unit(target: str, supplied_unit: str | None) -> str | None:
    """Use a documented target unit when the caller did not supply one."""
    if supplied_unit is not None:
        return supplied_unit
    return _TARGET_UNITS.get(target)


def _validated_source_file(
    source_file: Mapping[str, object] | None,
) -> dict[str, str] | None:
    """Validate the small provenance record written to experiment metadata."""
    if source_file is None:
        return None
    if not isinstance(source_file, Mapping):
        raise TypeError("source_file must be a mapping or None")
    relative_path = source_file.get("repository_relative_path")
    digest = source_file.get("sha256")
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("source_file.repository_relative_path must be non-empty")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("source_file.sha256 must be a lowercase SHA-256 digest")
    return {"repository_relative_path": relative_path, "sha256": digest}


def _copy_result_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy a result table, including mutable objects stored in object cells."""
    copied = frame.copy(deep=True)
    for column_position, dtype in enumerate(frame.dtypes):
        if pd.api.types.is_object_dtype(dtype):
            for row_position in range(len(frame)):
                copied.iat[row_position, column_position] = deepcopy(
                    frame.iat[row_position, column_position]
                )
    return copied


@dataclass(frozen=True)
class EvaluationResult:
    """Result and provenance for one completed test evaluation."""

    experiment_id: str
    model_name: str
    target_column: str
    feature_columns: tuple[str, ...]
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    configuration: dict[str, object]
    history: TrainingHistory | None = None
    input_type: str = "pointwise"
    window_length: int | None = None
    seed: int | None = None
    training_time: float | None = None
    parameter_count: int | None = None

    def __post_init__(self) -> None:
        """Detach saved results from the mutable objects supplied by callers."""
        if not isinstance(self.predictions, pd.DataFrame):
            raise TypeError("predictions must be a pandas DataFrame")
        if not isinstance(self.metrics, pd.DataFrame):
            raise TypeError("metrics must be a pandas DataFrame")
        if not isinstance(self.configuration, dict):
            raise TypeError("configuration must be a dictionary")
        object.__setattr__(
            self,
            "predictions",
            _copy_result_frame(object.__getattribute__(self, "predictions")),
        )
        object.__setattr__(
            self,
            "metrics",
            _copy_result_frame(object.__getattribute__(self, "metrics")),
        )
        object.__setattr__(
            self,
            "configuration",
            deepcopy(object.__getattribute__(self, "configuration")),
        )

    def __getattribute__(self, name: str) -> object:
        """Return defensive snapshots for mutable result payloads."""
        value = object.__getattribute__(self, name)
        if name in {"predictions", "metrics"}:
            return _copy_result_frame(value)
        if name == "configuration":
            return deepcopy(value)
        return value

    @property
    def target(self) -> str:
        """Compatibility alias for the target column name."""
        return self.target_column

    @property
    def y_true(self) -> np.ndarray:
        """Return a detached vector of reference values."""
        return self.predictions["actual"].to_numpy(dtype=np.float64, copy=True)

    @property
    def y_pred(self) -> np.ndarray:
        """Return a detached vector of predictions."""
        return self.predictions["predicted"].to_numpy(dtype=np.float64, copy=True)

    @property
    def timestamp(self) -> tuple[pd.Timestamp, ...]:
        """Return ordered evaluation timestamps."""
        frame = self.predictions
        if "timestamp" in frame:
            values = frame["timestamp"].tolist()
        elif {"Date", "Time"}.issubset(frame.columns):
            from .data.splitting import _metadata_timestamps

            values = _metadata_timestamps(frame.loc[:, ["Date", "Time"]])
        else:
            return ()
        return tuple(pd.Timestamp(value) for value in values)

    @property
    def observation_id(self) -> tuple[str, ...]:
        """Return ordered stable observation identities."""
        if "observation_id" not in self.predictions:
            return ()
        return tuple(self.predictions["observation_id"].tolist())


def _json_value(value: object) -> object:
    """Convert supported values to strict JSON values without lossy coercion."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return {"__type__": "pandas.Timestamp", "value": value.isoformat()}
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            return None
        return {
            "__type__": "numpy.datetime64",
            "value": np.datetime_as_string(value, unit="auto"),
        }
    if isinstance(value, datetime):
        return {"__type__": "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {"__type__": "date", "value": value.isoformat()}
    if isinstance(value, time):
        return {"__type__": "time", "value": value.isoformat()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        converted = float(value)
        if not np.isfinite(converted) or type(value)(converted) != value:
            raise ValueError("A NumPy floating value cannot be serialized losslessly")
        return converted
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("Non-finite values are not valid experiment JSON")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("JSON configuration mapping keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    raise TypeError(f"Unsupported experiment JSON value: {type(value).__name__}")


def _observation_ids(
    index_values: Sequence[object],
    metadata_values: Mapping[str, Sequence[object]],
    actual_values: Sequence[float],
) -> list[str]:
    """Encode stable row identities, disambiguating duplicate observations.

    IDs use typed index, metadata, and actual-target values plus a deterministic
    occurrence number for exact duplicates. Feature values are excluded so
    evaluations using different feature sets remain comparable. Without a
    source row ID, identical duplicate rows cannot be distinguished across a
    permutation; their occurrence numbers preserve their observed order.
    """
    if len(index_values) != len(actual_values) or any(
        len(values) != len(index_values) for values in metadata_values.values()
    ):
        raise ValueError("Observation identity inputs must have matching lengths")

    occurrences: dict[str, int] = {}
    identifiers: list[str] = []
    for position, (index_value, actual_value) in enumerate(
        zip(index_values, actual_values)
    ):
        metadata = {
            name: values[position] for name, values in metadata_values.items()
        }
        base = {
            "index": _json_value(index_value),
            "metadata": _json_value(metadata),
            "actual": _json_value(float(actual_value)),
        }
        canonical = json.dumps(
            base, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        occurrence = occurrences.get(canonical, 0)
        occurrences[canonical] = occurrence + 1
        identifiers.append(
            json.dumps(
                {**base, "duplicate_ordinal": occurrence},
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
        )
    return identifiers


def _model_configuration(
    model: BaseRegressor,
    supplied: Mapping[str, object] | None,
) -> tuple[dict[str, object], TrainingHistory | None]:
    """Capture parameters exposed by the built-in model and trainer objects."""
    if supplied is not None and not isinstance(supplied, Mapping):
        raise TypeError("model_parameters must be a mapping or None")

    parameters: dict[str, object] = {}
    history: TrainingHistory | None = None
    if isinstance(model, RBFRegressor):
        parameters.update(
            seed=model.seed,
            n_centers_candidates=model.n_centers_candidates,
            width_multiplier_candidates=model.width_multiplier_candidates,
            alpha_candidates=model.alpha_candidates,
            selected_n_centers=model.n_centers_,
            base_width=model.base_width_,
            selected_sigma=model.sigma_,
            selected_width_multiplier=model.width_multiplier_,
            selected_alpha=model.alpha_,
            kmeans_n_init=KMEANS_N_INIT,
            kmeans_algorithm=KMEANS_ALGORITHM,
            center_method="KMeans fitted to train features only",
            width_formula=(
                "sigma = width_multiplier * median(nearest-neighbor distances "
                "among K-Means centers)"
            ),
            ridge_objective=(
                "(1/n) * ||Phi @ w + b - y||^2 + alpha * ||w||^2; "
                "intercept is unpenalized"
            ),
            invalid_candidates=model.invalid_candidates_,
            trainer_class=type(model.trainer).__name__,
        )
    elif isinstance(model, LinearRegression):
        parameters.update(
            fit_intercept=model.fit_intercept,
            rcond=model.rcond,
            trainer_class=type(model.trainer).__name__,
        )
    elif isinstance(model, MLP):
        parameters.update(
            hidden_layers=model.hidden_layers,
            activation=model.activation,
            trainer_class=type(model.trainer).__name__,
        )
        trainer_names = (
            "optimizer",
            "learning_rate",
            "epochs",
            "batch_size",
            "seed",
            "patience",
            "min_delta",
            "initial_damping_",
            "final_damping_",
            "accepted_steps_",
            "rejected_steps_",
            "iterations_",
            "stop_reason_",
            "best_validation_step_",
            "training_time_",
            "max_iterations",
            "min_damping",
            "max_damping",
            "damping_increase",
            "damping_decrease",
            "max_damping_trials",
            "jacobian_chunk_size",
        )
        parameters["trainer"] = {
            name: getattr(model.trainer, name)
            for name in trainer_names
            if hasattr(model.trainer, name)
        }
        parameters["unavailable_trainer_settings"] = [
            name for name in trainer_names if not hasattr(model.trainer, name)
        ]
        history = model.history_
        trainer = model.trainer
        if hasattr(trainer, "training_time_"):
            parameters["training_time"] = trainer.training_time_
        if hasattr(trainer, "accepted_steps_"):
            parameters["lm"] = {
                name: getattr(trainer, name)
                for name in trainer_names
                if name.endswith("_") and hasattr(trainer, name)
            }
    else:
        parameters["configuration_status"] = (
            "No built-in parameter adapter exists for this model class"
        )
    parameters["caller_supplied"] = {} if supplied is None else dict(supplied)
    return parameters, history


def evaluate_predictions(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    *,
    timestamps: Sequence[object],
    observation_ids: Sequence[str],
    target: str,
    model_name: str,
    feature_columns: Sequence[str] = (),
    experiment_id: str | None = None,
    input_type: str = "pointwise",
    window_length: int | None = None,
    seed: int | None = None,
    configuration: Mapping[str, object] | None = None,
    training_time: float | None = None,
    parameter_count: int | None = None,
    experiment_type: str = "primary",
    target_unit: str | None = None,
    source_file: Mapping[str, object] | None = None,
) -> EvaluationResult:
    """Evaluate externally produced predictions without fitting or selection.

    This model-independent entry point is shared by pointwise and sequence
    predictors. The caller supplies ordered timestamps and stable observation
    IDs; no training, preprocessing, or hyperparameter selection occurs here.
    """
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a non-empty string")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(input_type, str) or input_type not in {"pointwise", "sequence"}:
        raise ValueError("input_type must be 'pointwise' or 'sequence'")
    if input_type == "pointwise" and window_length is not None:
        raise ValueError("window_length is only valid for sequence inputs")
    if input_type == "sequence" and window_length not in {6, 12, 24}:
        raise ValueError("sequence window_length must be 6, 12, or 24")
    if not isinstance(experiment_type, str) or not experiment_type.strip():
        raise ValueError("experiment_type must be a non-empty string")
    if target_unit is not None and (
        not isinstance(target_unit, str) or not target_unit.strip()
    ):
        raise ValueError("target_unit must be a non-empty string or None")
    target_unit = _resolved_target_unit(target, target_unit)
    source_file_record = _validated_source_file(source_file)
    if configuration is not None and not isinstance(configuration, Mapping):
        raise TypeError("configuration must be a mapping or None")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")
    if parameter_count is not None and (
        isinstance(parameter_count, bool)
        or not isinstance(parameter_count, int)
        or parameter_count < 0
    ):
        raise ValueError("parameter_count must be a non-negative integer or None")
    if training_time is not None and (
        isinstance(training_time, bool)
        or not isinstance(training_time, (int, float, np.number))
        or not np.isfinite(training_time)
        or training_time < 0
    ):
        raise ValueError("training_time must be a finite non-negative number or None")
    if experiment_id is None:
        experiment_id = uuid4().hex
    if not isinstance(experiment_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", experiment_id
    ):
        raise ValueError("experiment_id must be a safe 1-80 character identifier")

    if isinstance(timestamps, (str, bytes)) or isinstance(observation_ids, (str, bytes)):
        raise TypeError("timestamps and observation_ids must be sequences")
    try:
        timestamp_values = pd.DatetimeIndex(
            [pd.Timestamp(value) for value in timestamps]
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("timestamps must contain valid datetime values") from error
    identifiers = tuple(observation_ids)
    if len(timestamp_values) == 0:
        raise ValueError("At least one prediction is required")
    if len(timestamp_values) != len(identifiers):
        raise ValueError("timestamps and observation_ids must have matching lengths")
    if timestamp_values.hasnans or timestamp_values.has_duplicates:
        raise ValueError("timestamps must be valid and unique")
    if not timestamp_values.is_monotonic_increasing:
        raise ValueError("timestamps must be in chronological order")
    if any(not isinstance(value, str) or not value for value in identifiers):
        raise TypeError("observation_ids must be non-empty strings")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("observation_ids must be unique")
    features = tuple(feature_columns)
    if any(not isinstance(value, str) or not value for value in features):
        raise TypeError("feature_columns must contain non-empty strings")
    if len(set(features)) != len(features):
        raise ValueError("feature_columns must not contain duplicates")
    if target in features:
        raise ValueError("target must not appear in feature_columns")

    actual, predicted = _validate_inputs(y_true, y_pred)
    if len(actual) != len(timestamp_values):
        raise ValueError("timestamps, observation_ids, and predictions must align")
    metric_values: dict[str, float | str] = calculate_regression_metrics(
        actual, predicted
    )
    undefined_metrics: dict[str, str] = {}
    if actual.size < 2:
        metric_values["r2"] = UNDEFINED_METRIC
        undefined_metrics["r2"] = "R2 requires at least two observations"
        metric_values["spearman"] = UNDEFINED_METRIC
        undefined_metrics["spearman"] = (
            "Spearman correlation requires at least two observations"
        )
    else:
        if np.equal(actual, actual[0]).all():
            metric_values["r2"] = UNDEFINED_METRIC
            undefined_metrics["r2"] = "R2 is undefined for a constant target"
        else:
            metric_values["r2"] = calculate_r2(actual, predicted)
        if np.equal(actual, actual[0]).all() or np.equal(
            predicted, predicted[0]
        ).all():
            metric_values["spearman"] = UNDEFINED_METRIC
            undefined_metrics["spearman"] = (
                "Spearman correlation is undefined for a constant input"
            )
        else:
            metric_values["spearman"] = calculate_spearman(actual, predicted)

    if np.equal(actual, 0.0).any():
        reason = "Relative metrics are undefined when y_true contains zero"
        for name in ("mre", "std_re", "mape"):
            metric_values[name] = UNDEFINED_METRIC
            undefined_metrics[name] = reason
    else:
        metric_values.update(calculate_relative_metrics(actual, predicted))

    prediction_frame = pd.DataFrame(
        {
            "test_position": np.arange(len(actual), dtype=np.int64),
            "timestamp": timestamp_values,
            "observation_id": identifiers,
            "actual": actual,
            "predicted": predicted,
            "residual": predicted - actual,
        }
    )
    metric_row: dict[str, object] = {
        "experiment_id": experiment_id,
        "model": model_name,
        "target": target,
        "experiment_type": experiment_type,
        "features": json.dumps(list(features), ensure_ascii=False),
        "test_observations": len(actual),
        **metric_values,
        "undefined_metrics": json.dumps(
            undefined_metrics, ensure_ascii=False, sort_keys=True
        ),
        "input_type": input_type,
        "window_length": window_length,
        "seed": seed,
        "training_time": None if training_time is None else float(training_time),
        "parameter_count": parameter_count,
    }
    generated_configuration: dict[str, object] = {
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {"class": model_name},
        "target": {"column": target, "unit": target_unit},
        "source_file": source_file_record,
        "features": list(features),
        "experiment_type": experiment_type,
        "input_type": input_type,
        "window_length": window_length,
        "seed": seed,
        "training_time": None if training_time is None else float(training_time),
        "parameter_count": parameter_count,
        "metrics": metric_values,
        "undefined_metrics": undefined_metrics,
        "test_observation_ids": list(identifiers),
        "test_timestamps": [value.isoformat() for value in timestamp_values],
        "software_versions": _versions(),
        "supplied_configuration": {} if configuration is None else dict(configuration),
    }
    json_configuration = _json_value(generated_configuration)
    if not isinstance(json_configuration, dict):
        raise TypeError("Experiment configuration must serialize to a JSON object")
    return EvaluationResult(
        experiment_id=experiment_id,
        model_name=model_name,
        target_column=target,
        feature_columns=features,
        predictions=prediction_frame,
        metrics=pd.DataFrame([metric_row]),
        configuration=json_configuration,
        input_type=input_type,
        window_length=window_length,
        seed=seed,
        training_time=None if training_time is None else float(training_time),
        parameter_count=parameter_count,
    )


def _versions() -> dict[str, str]:
    """Return the numerical, ML, and plotting library versions."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "pytorch": torch.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _iso(value: datetime | pd.Timestamp) -> str:
    """Format a known split boundary using ISO-8601."""
    return pd.Timestamp(value).isoformat()


def evaluate_model(
    result: pipeline.PipelineResult,
    model: BaseRegressor,
    *,
    experiment_id: str | None = None,
    data_source: str | Path | None = None,
    target_unit: str | None = None,
    model_parameters: Mapping[str, object] | None = None,
) -> EvaluationResult:
    """Evaluate a fitted model on test rows without fitting or selecting it.

    Metrics are calculated from the same actual/predicted arrays used in the
    prediction table. Mathematically undefined metrics are recorded as the
    explicit string ``"undefined"`` with a reason; invalid inputs and
    unrepresentable numerical results still raise an error.
    """
    if not isinstance(result, pipeline.PipelineResult):
        raise TypeError("result must be a PipelineResult")
    if not isinstance(model, BaseRegressor):
        raise TypeError("model must be a fitted BaseRegressor")
    if experiment_id is None:
        experiment_id = uuid4().hex
    if not isinstance(experiment_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", experiment_id
    ):
        raise ValueError("experiment_id must be a safe 1-80 character identifier")
    if target_unit is not None and (
        not isinstance(target_unit, str) or not target_unit.strip()
    ):
        raise ValueError("target_unit must be a non-empty string or None")
    X_test = result.X_test
    y_test = result.y_test
    metadata = result.metadata_test
    if not isinstance(X_test, pd.DataFrame) or not isinstance(y_test, pd.Series):
        raise TypeError("PipelineResult test X and y must be DataFrame and Series")
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError("PipelineResult test metadata must be a DataFrame")
    if len(X_test) == 0:
        raise ValueError("Test partition must contain at least one observation")
    if not (len(X_test) == len(y_test) == len(metadata)):
        raise ValueError("Test X, y, and metadata row counts must match")
    if not (
        X_test.index.equals(y_test.index)
        and X_test.index.equals(metadata.index)
    ):
        raise ValueError("Test X, y, and metadata indices must align in row order")
    if not (
        X_test.index.equals(result.split.test.X.index)
        and y_test.equals(result.split.test.y)
        and metadata.equals(result.split.test.metadata)
        and X_test.columns.equals(result.split.test.X.columns)
    ):
        raise ValueError("PipelineResult test partitions do not match the split")

    target = result.prepared_dataset.target_column
    target_unit = _resolved_target_unit(target, target_unit)
    features = tuple(result.prepared_dataset.X.columns.tolist())
    if target != result.split.target_column:
        raise ValueError("Prepared target and split target do not match")
    if tuple(X_test.columns.tolist()) != features:
        raise ValueError("Test feature columns differ from prepared feature columns")
    if target in features:
        raise ValueError("Target column must not appear among evaluation features")

    try:
        fitted_features = tuple(model.feature_names_in_.tolist())
    except RuntimeError as error:
        raise RuntimeError(
            "evaluate_model requires a successfully fitted model"
        ) from error
    if fitted_features != tuple(X_test.columns.tolist()):
        raise ValueError("Fitted model feature schema does not match test features")
    evaluation_seed = (
        model.seed
        if isinstance(model, RBFRegressor)
        else getattr(getattr(model, "trainer", None), "seed", None)
    )

    actual = y_test.to_numpy(dtype=np.float64, copy=True)
    predicted = np.asarray(model.predict(X_test), dtype=np.float64)
    if predicted.shape != (len(X_test),):
        raise ValueError(
            f"Model predictions must have shape ({len(X_test)},), got {predicted.shape}"
        )
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Test targets and predictions must be finite")
    try:
        with np.errstate(over="raise", invalid="raise"):
            residual = predicted - actual
    except FloatingPointError as error:
        raise ValueError("Test residual calculation overflowed") from error
    if not np.isfinite(residual).all():
        raise ValueError("Test residuals contain NaN or infinity")

    metric_values: dict[str, float | str] = calculate_regression_metrics(
        actual, predicted
    )
    undefined_metrics: dict[str, str] = {}
    if actual.size < 2:
        metric_values["r2"] = UNDEFINED_METRIC
        undefined_metrics["r2"] = "R2 requires at least two observations"
    elif np.equal(actual, actual[0]).all():
        metric_values["r2"] = UNDEFINED_METRIC
        undefined_metrics["r2"] = "R2 is undefined for a constant target"
    else:
        metric_values["r2"] = calculate_r2(actual, predicted)

    if np.equal(actual, 0.0).any():
        reason = "Relative metrics are undefined when y_true contains zero"
        for name in ("mre", "std_re", "mape"):
            metric_values[name] = UNDEFINED_METRIC
            undefined_metrics[name] = reason
    else:
        metric_values.update(calculate_relative_metrics(actual, predicted))

    if actual.size < 2:
        metric_values["spearman"] = UNDEFINED_METRIC
        undefined_metrics["spearman"] = (
            "Spearman correlation requires at least two observations"
        )
    elif np.equal(actual, actual[0]).all() or np.equal(
        predicted, predicted[0]
    ).all():
        metric_values["spearman"] = UNDEFINED_METRIC
        undefined_metrics["spearman"] = (
            "Spearman correlation is undefined for a constant input"
        )
    else:
        metric_values["spearman"] = calculate_spearman(actual, predicted)

    metadata_values = {
        str(column): metadata.iloc[:, position].to_numpy(copy=True)
        for position, column in enumerate(metadata.columns)
    }
    rows: dict[str, object] = {
        "test_position": np.arange(len(X_test), dtype=np.int64),
        "timestamp": _metadata_timestamps(metadata),
        "observation_id": _observation_ids(
            X_test.index.tolist(), metadata_values, actual.tolist()
        ),
        "row_index": X_test.index.to_numpy(copy=True),
    }
    rows.update(metadata_values)
    rows.update(actual=actual, predicted=predicted, residual=residual)
    prediction_frame = pd.DataFrame(rows, index=pd.RangeIndex(len(X_test)))

    model_config, history = _model_configuration(model, model_parameters)
    metric_row: dict[str, object] = {
        "experiment_id": experiment_id,
        "model": type(model).__name__,
        "target": target,
        "experiment_type": result.prepared_dataset.experiment_type,
        "features": json.dumps(list(features), ensure_ascii=False),
        "test_observations": len(X_test),
        **metric_values,
        "undefined_metrics": json.dumps(
            undefined_metrics,
            ensure_ascii=False,
            sort_keys=True,
        ),
        "input_type": "pointwise",
        "window_length": None,
        "seed": evaluation_seed,
        "training_time": getattr(getattr(model, "trainer", None), "training_time_", None),
        "parameter_count": (
            sum(parameter.numel() for parameter in model.network_.parameters())
            if isinstance(model, MLP)
            else None
        ),
    }
    split = result.split
    partitions = {
        name: {
            "start": _iso(getattr(split, name).start_timestamp),
            "end": _iso(getattr(split, name).end_timestamp),
            "observations": getattr(split, name).row_count,
        }
        for name in ("train", "validation", "test")
    }
    configuration: dict[str, object] = {
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {"class": type(model).__name__, "parameters": model_config},
        "target": {"column": target, "unit": target_unit},
        "features": list(features),
        "experiment_type": result.prepared_dataset.experiment_type,
        "input_type": "pointwise",
        "window_length": None,
        "seed": evaluation_seed,
        "training_time": getattr(getattr(model, "trainer", None), "training_time_", None),
        "parameter_count": (
            sum(parameter.numel() for parameter in model.network_.parameters())
            if isinstance(model, MLP)
            else None
        ),
        "data_source": (
            {"value": str(data_source), "status": "provided"}
            if data_source is not None
            else {
                "value": None,
                "status": "unavailable; no caller-provided source label",
            }
        ),
        "source_file": _validated_source_file(
            (
                {
                    "repository_relative_path": result.source_relative_path,
                    "sha256": result.source_sha256,
                }
                if result.source_relative_path is not None
                and result.source_sha256 is not None
                else None
            )
        ),
        "split": {
            "strategy": "chronological timestamp intervals",
            "train_end": _iso(split.train_end),
            "validation_end": _iso(split.validation_end),
            "partitions": partitions,
        },
        "preprocessing": {
            "imputation_strategy": result.preprocessor.imputation_strategy,
            "scaling": result.preprocessor.scaling,
            "fit_partition": "train",
        },
        "training_history": (
            {
                "train_losses": list(history.train_losses),
                "validation_losses": list(history.validation_losses),
                "best_epoch": history.best_epoch,
                "epochs_completed": history.epochs_completed,
                "stopped_early": history.stopped_early,
                "epoch_numbering": "1-based; loss index 0 is epoch 1",
                "loss_definition": "MSE in squared target units",
                "losses_are_epoch_end_values": True,
                "losses_recomputed_after_best_weight_restore": False,
                "best_weights_restored": history.best_weights_restored,
            }
            if history is not None
            else None
        ),
        "metrics": metric_values,
        "undefined_metrics": undefined_metrics,
        "test_observation_ids": prediction_frame["observation_id"].tolist(),
        "software_versions": _versions(),
    }
    json_configuration = _json_value(configuration)
    if not isinstance(json_configuration, dict):
        raise TypeError("Experiment configuration must serialize to a JSON object")
    return EvaluationResult(
        experiment_id=experiment_id,
        model_name=type(model).__name__,
        target_column=target,
        feature_columns=features,
        predictions=prediction_frame,
        metrics=pd.DataFrame([metric_row]),
        configuration=json_configuration,
        history=history,
        input_type="pointwise",
        seed=evaluation_seed,
    )


def compare_evaluations(
    evaluations: Sequence[EvaluationResult],
) -> pd.DataFrame:
    """Return comparable metrics only for identical ordered target observations."""
    if isinstance(evaluations, (str, bytes)) or not isinstance(
        evaluations, Sequence
    ):
        raise TypeError("evaluations must be a sequence of EvaluationResult values")
    if len(evaluations) < 2:
        raise ValueError("At least two evaluations are required for comparison")
    if any(not isinstance(item, EvaluationResult) for item in evaluations):
        raise TypeError("Every comparison item must be an EvaluationResult")
    reference = evaluations[0]
    _validate_comparison_record(reference)
    reference_ids = tuple(reference.predictions["observation_id"].tolist())
    reference_timestamps = reference.timestamp
    if len(reference_timestamps) != len(reference_ids):
        raise ValueError("Evaluation timestamps are required for comparison")
    reference_actual = reference.predictions["actual"].to_numpy(dtype=np.float64)
    if len(set(reference_ids)) != len(reference_ids):
        raise ValueError("Evaluation test observation identities must be unique")
    for item in evaluations[1:]:
        _validate_comparison_record(item)
        if item.target_column != reference.target_column:
            raise ValueError("Evaluations must use the same target variable")
        if tuple(item.predictions["observation_id"].tolist()) != reference_ids:
            raise ValueError(
                "Evaluations must use the same test observation identities "
                "in the same order"
            )
        if item.timestamp != reference_timestamps:
            raise ValueError(
                "Evaluations must use the same timestamps in the same order"
            )
        actual = item.predictions["actual"].to_numpy(dtype=np.float64)
        if not np.array_equal(actual, reference_actual):
            raise ValueError("Test actual values differ between evaluations")
    return pd.concat([item.metrics.copy() for item in evaluations], ignore_index=True)


def _validate_comparison_record(evaluation: EvaluationResult) -> None:
    """Ensure exported comparison metadata matches each evaluation record."""
    if not isinstance(evaluation.predictions, pd.DataFrame) or not {
        "observation_id",
        "actual",
    }.issubset(evaluation.predictions.columns):
        raise ValueError("Evaluation predictions lack comparison identity fields")
    if len(evaluation.timestamp) != len(evaluation.predictions):
        raise ValueError("Evaluation predictions lack valid timestamps")
    if not isinstance(evaluation.metrics, pd.DataFrame) or len(evaluation.metrics) != 1:
        raise ValueError("Each evaluation must contain exactly one metrics row")
    row = evaluation.metrics.iloc[0]
    expected = {
        "experiment_id": evaluation.experiment_id,
        "model": evaluation.model_name,
        "target": evaluation.target_column,
        "experiment_type": evaluation.configuration.get("experiment_type"),
        "test_observations": len(evaluation.predictions),
        "input_type": evaluation.input_type,
        "window_length": evaluation.window_length,
        "seed": evaluation.seed,
        "training_time": evaluation.training_time,
        "parameter_count": evaluation.parameter_count,
    }
    if any(row.get(name) != value for name, value in expected.items()):
        raise ValueError("Evaluation metrics metadata is inconsistent")
    try:
        row_features = json.loads(row["features"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Evaluation metric features are not valid JSON") from error
    if row_features != list(evaluation.feature_columns):
        raise ValueError("Evaluation metric features are inconsistent")
    try:
        undefined_metrics = json.loads(row["undefined_metrics"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Undefined metric metadata is not valid JSON") from error
    if not isinstance(undefined_metrics, dict) or any(
        name not in _METRIC_NAMES or not isinstance(reason, str)
        for name, reason in undefined_metrics.items()
    ):
        raise ValueError("Undefined metric metadata is inconsistent")
    if any(
        (row.get(name) == UNDEFINED_METRIC) != (name in undefined_metrics)
        for name in _METRIC_NAMES
    ):
        raise ValueError("Undefined metric values and reasons do not match")


def create_diagnostic_figures(
    evaluation: EvaluationResult,
    *,
    target_unit: str | None = None,
) -> dict[str, Figure]:
    """Create actual/predicted and residual plots, plus MLP history if available."""
    if not isinstance(evaluation, EvaluationResult):
        raise TypeError("evaluation must be an EvaluationResult")
    if target_unit is not None and (
        not isinstance(target_unit, str) or not target_unit.strip()
    ):
        raise ValueError("target_unit must be a non-empty string or None")
    frame = evaluation.predictions
    actual = frame["actual"].to_numpy(dtype=np.float64)
    predicted = frame["predicted"].to_numpy(dtype=np.float64)
    residual = frame["residual"].to_numpy(dtype=np.float64)
    unit = f" ({target_unit})" if target_unit else " (unit unspecified)"
    figures: dict[str, Figure] = {}

    actual_figure = Figure(figsize=(6.4, 5.0), constrained_layout=True)
    FigureCanvasAgg(actual_figure)
    axes = actual_figure.subplots()
    axes.scatter(actual, predicted, alpha=0.7)
    lower = float(min(np.min(actual), np.min(predicted)))
    upper = float(max(np.max(actual), np.max(predicted)))
    if lower == upper:
        margin = max(abs(lower) * 0.05, 0.5)
        lower -= margin
        upper += margin
    axes.plot([lower, upper], [lower, upper], "k--", label="y = x")
    axes.set_xlabel(f"Actual{unit}")
    axes.set_ylabel(f"Predicted{unit}")
    axes.set_title(
        f"Actual vs. predicted — {evaluation.model_name}, "
        f"{evaluation.target_column}"
    )
    axes.legend()
    figures["actual_vs_predicted"] = actual_figure

    residual_figure = Figure(figsize=(6.4, 5.0), constrained_layout=True)
    FigureCanvasAgg(residual_figure)
    axes = residual_figure.subplots()
    axes.scatter(predicted, residual, alpha=0.7)
    axes.axhline(0.0, color="black", linestyle="--", label="zero residual")
    axes.set_xlabel(f"Predicted{unit}")
    axes.set_ylabel(f"Residual (predicted − actual){unit}")
    axes.set_title(
        f"Residual diagnostics — {evaluation.model_name}, "
        f"{evaluation.target_column}"
    )
    axes.legend()
    figures["residuals"] = residual_figure

    if evaluation.model_name == "MLP":
        if evaluation.history is None:
            raise ValueError("MLP evaluation is missing its TrainingHistory")
        history = evaluation.history
        figure = Figure(figsize=(6.4, 5.0), constrained_layout=True)
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        epochs = np.arange(1, history.epochs_completed + 1)
        axes.plot(epochs, history.train_losses, label="Train MSE")
        if history.validation_losses:
            axes.plot(epochs, history.validation_losses, label="Validation MSE")
        if history.best_epoch is not None:
            axes.axvline(
                history.best_epoch,
                color="black",
                linestyle="--",
                label=f"Best validation epoch: {history.best_epoch}",
            )
            if history.best_weights_restored is True:
                note = "Fitted weights restored from best validation epoch."
            elif history.best_weights_restored is False:
                note = "Best validation epoch recorded; weights were not restored."
            else:
                note = "Best validation epoch recorded; weight restoration unavailable."
        else:
            note = "No validation history; no best epoch was selected."
        if history.stopped_early:
            note += " Early stopping occurred."
        note += (
            " Losses are epoch-end values; the final loss is not recomputed "
            "after best-weight restoration."
        )
        axes.set_xlabel("Epoch")
        axes.set_ylabel("MSE (squared target units)")
        axes.set_title(f"Training history — {evaluation.model_name}")
        axes.text(
            0.01,
            0.01,
            note,
            transform=axes.transAxes,
            fontsize=8,
            va="bottom",
        )
        axes.legend()
        figures["training_loss"] = figure
    return figures


def _slug(value: str) -> str:
    """Create a readable, filesystem-safe filename component."""
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", value).strip("-.")
    return slug or "unnamed"


def _figure_bytes(figure: Figure) -> bytes:
    """Render a diagnostic figure to PNG bytes without an intermediate file."""
    output = BytesIO()
    figure.savefig(output, format="png", dpi=150)
    return output.getvalue()


def _write_exclusive(artifacts: Sequence[tuple[Path, bytes]]) -> None:
    """Write without overwriting and roll back files created on any failure."""
    created: list[Path] = []
    try:
        for path, content in artifacts:
            with path.open("xb") as stream:
                created.append(path)
                stream.write(content)
    except BaseException:
        for path in reversed(created):
            try:
                path.unlink()
            except OSError:
                pass
        raise


def save_evaluation(
    evaluation: EvaluationResult,
    *,
    results_root: str | Path | None = None,
    target_unit: str | None = None,
) -> dict[str, Path]:
    """Save prediction/metric CSVs, PNG diagnostics, and a JSON completion record.

    Existing artifacts are never overwritten. The JSON configuration is written
    last and marks a completed record; ordinary write failures remove files
    created during that attempt.
    """
    if not isinstance(evaluation, EvaluationResult):
        raise TypeError("evaluation must be an EvaluationResult")
    root = (
        Path(__file__).resolve().parents[1] / "Deney_Sonuclari"
        if results_root is None
        else Path(results_root)
    )
    metrics_directory = root / "metrics"
    plots_directory = root / "plots"
    metrics_directory.mkdir(parents=True, exist_ok=True)
    plots_directory.mkdir(parents=True, exist_ok=True)
    prefix = (
        f"{evaluation.experiment_id}_{_slug(evaluation.target_column)}_"
        f"{_slug(evaluation.model_name)}"
    )
    paths = {
        "predictions": metrics_directory / f"{prefix}_predictions.csv",
        "metrics": metrics_directory / f"{prefix}_metrics.csv",
        "actual_vs_predicted": plots_directory / f"{prefix}_actual_vs_predicted.png",
        "residuals": plots_directory / f"{prefix}_residuals.png",
    }
    if evaluation.model_name == "MLP":
        paths["training_loss"] = plots_directory / f"{prefix}_training_loss.png"
    paths["configuration"] = metrics_directory / f"{prefix}_config.json"

    unit = target_unit
    if unit is None:
        target_data = evaluation.configuration.get("target")
        if isinstance(target_data, Mapping):
            stored_unit = target_data.get("unit")
            if isinstance(stored_unit, str):
                unit = stored_unit
    figures = create_diagnostic_figures(evaluation, target_unit=unit)
    artifacts: list[tuple[Path, bytes]] = [
        (
            paths["predictions"],
            evaluation.predictions.to_csv(index=False).encode("utf-8-sig"),
        ),
        (
            paths["metrics"],
            evaluation.metrics.to_csv(index=False).encode("utf-8-sig"),
        ),
    ]
    artifacts.extend(
        (paths[name], _figure_bytes(figure)) for name, figure in figures.items()
    )
    config_bytes = (
        json.dumps(
            _json_value(evaluation.configuration),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    artifacts.append((paths["configuration"], config_bytes))
    try:
        _write_exclusive(artifacts)
    finally:
        for figure in figures.values():
            figure.clear()
    return paths
