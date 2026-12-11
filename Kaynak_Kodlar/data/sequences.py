"""Leakage-safe, timestamp-preserving sequence data utilities for UCI data."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from .d2_protocol import D2_FEATURE_COLUMNS, D2_TARGET
from .loader import EXPECTED_COLUMNS
from .preparation import _validate_dataframe
from .splitting import (
    _boundary_timestamp,
    _ensure_same_timezone,
    _metadata_timestamps,
    _validate_strictly_increasing,
)

SEQUENCE_TARGET = D2_TARGET
SEQUENCE_FEATURE_COLUMNS = D2_FEATURE_COLUMNS
SEQUENCE_LENGTHS: tuple[int, ...] = (6, 12, 24)
_MEASUREMENT_COLUMNS = tuple(column for column in EXPECTED_COLUMNS[2:])
_ONE_HOUR = pd.Timedelta(hours=1)


def _copy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return an independent frame while preserving row labels and column order."""
    return frame.copy(deep=True)


def _copy_series(series: pd.Series) -> pd.Series:
    """Return an independent series while preserving row labels."""
    return series.copy(deep=True)


def _validate_sequence_features(
    target_column: str,
    feature_columns: Sequence[str] | None,
) -> tuple[str, ...]:
    """Require the fixed primary target and exact ordered safe feature schema."""
    if target_column != SEQUENCE_TARGET:
        raise ValueError(f"Sequence data supports only target {SEQUENCE_TARGET!r}")
    if feature_columns is None:
        return SEQUENCE_FEATURE_COLUMNS
    if isinstance(feature_columns, (str, bytes)) or not isinstance(
        feature_columns, Sequence
    ):
        raise TypeError("feature_columns must be an ordered sequence of names")
    supplied = tuple(feature_columns)
    forbidden = {
        "PT08.S2(NMHC)",
        "CO(GT)",
        "NMHC(GT)",
        "NOx(GT)",
        "NO2(GT)",
        SEQUENCE_TARGET,
        "AH",
        "Date",
        "Time",
    }
    present_forbidden = [name for name in supplied if name in forbidden]
    if present_forbidden:
        raise ValueError(
            f"Forbidden sequence input columns: {present_forbidden}"
        )
    if supplied != SEQUENCE_FEATURE_COLUMNS:
        raise ValueError(
            "Sequence features must exactly match the ordered primary feature "
            f"list: {list(SEQUENCE_FEATURE_COLUMNS)}"
        )
    return supplied


@dataclass(frozen=True)
class SequenceTimeline:
    """Raw-hour feature timeline, retaining rows whose target is missing."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    target_column: str = SEQUENCE_TARGET
    feature_columns: tuple[str, ...] = SEQUENCE_FEATURE_COLUMNS

    def __post_init__(self) -> None:
        if not isinstance(self.X, pd.DataFrame) or not isinstance(
            self.y, pd.Series
        ):
            raise TypeError("X must be a DataFrame and y must be a Series")
        if not isinstance(self.metadata, pd.DataFrame):
            raise TypeError("metadata must be a pandas DataFrame")
        if self.target_column != SEQUENCE_TARGET:
            raise ValueError(f"target_column must be {SEQUENCE_TARGET!r}")
        if tuple(self.feature_columns) != SEQUENCE_FEATURE_COLUMNS:
            raise ValueError("Sequence feature order does not match the safe schema")
        if tuple(self.X.columns) != SEQUENCE_FEATURE_COLUMNS:
            raise ValueError("X columns do not match the safe sequence schema")
        if not (len(self.X) == len(self.y) == len(self.metadata)):
            raise ValueError("X, y, and metadata must have matching row counts")
        if not (
            self.X.index.equals(self.y.index)
            and self.X.index.equals(self.metadata.index)
        ):
            raise ValueError("X, y, and metadata indices must match")
        if self.X.empty:
            raise ValueError("Sequence timeline must not be empty")
        if not {"Date", "Time"}.issubset(self.metadata.columns):
            raise ValueError("Sequence metadata must contain Date and Time")
        timestamps = _metadata_timestamps(self.metadata)
        _validate_strictly_increasing(timestamps)
        x_values = self.X.to_numpy(dtype=np.float64, na_value=np.nan)
        y_values = self.y.to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(x_values).any() or np.isinf(y_values).any():
            raise ValueError("Sequence measurements cannot contain infinity")
        if (x_values == -200).any() or (y_values == -200).any():
            raise ValueError("-200 must be converted to missing values")

    @property
    def rows(self) -> int:
        return len(self.X)

    @property
    def missing_target_rows(self) -> int:
        return int(self.y.isna().sum())


def prepare_sequence_timeline(
    dataframe: pd.DataFrame,
    *,
    target_column: str = SEQUENCE_TARGET,
    feature_columns: Sequence[str] | None = None,
) -> SequenceTimeline:
    """Validate and sanitize a full timestamped sequence source without dropping targets.

    The caller should run :func:`validate_dataset` before this function in an
    end-to-end pipeline. Unlike ``prepare_dataset``, missing-target rows remain
    in X so their allowed sensor measurements can be historical inputs.
    """
    features = _validate_sequence_features(target_column, feature_columns)
    _validate_dataframe(dataframe)

    measurement_values = dataframe.loc[:, _MEASUREMENT_COLUMNS].copy(deep=True)
    measurement_values = measurement_values.mask(measurement_values.eq(-200))
    X = _copy_frame(measurement_values.loc[:, features])
    y = _copy_series(measurement_values[target_column].rename(target_column))
    metadata = _copy_frame(dataframe.loc[:, ["Date", "Time"]])
    return SequenceTimeline(
        X=X,
        y=y,
        metadata=metadata,
        target_column=target_column,
        feature_columns=features,
    )


@dataclass(frozen=True)
class SequenceDataPartition:
    """Preprocessed feature timeline for one isolated chronological interval."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.X, pd.DataFrame) or not isinstance(
            self.y, pd.Series
        ):
            raise TypeError("Partition X must be a DataFrame and y a Series")
        if not isinstance(self.metadata, pd.DataFrame):
            raise TypeError("Partition metadata must be a DataFrame")
        if not (len(self.X) == len(self.y) == len(self.metadata)):
            raise ValueError("Partition X, y, and metadata row counts must match")
        if not (
            self.X.index.equals(self.y.index)
            and self.X.index.equals(self.metadata.index)
        ):
            raise ValueError("Partition X, y, and metadata indices must match")
        if self.X.empty:
            raise ValueError("Sequence data partitions must not be empty")
        if tuple(self.X.columns) != SEQUENCE_FEATURE_COLUMNS:
            raise ValueError("Partition X columns do not match safe feature order")
        feature_values = self.X.to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(feature_values).any() or (feature_values == -200).any():
            raise ValueError("Partition X must use NaN, not -200 or infinity")
        timestamps = _metadata_timestamps(self.metadata)
        _validate_strictly_increasing(timestamps)
        target_values = self.y.to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(target_values).any() or (target_values == -200).any():
            raise ValueError("Partition targets must use NaN, not -200 or infinity")

    @property
    def rows(self) -> int:
        return len(self.X)

    @property
    def start_timestamp(self) -> pd.Timestamp:
        return _partition_timestamps(self)[0]

    @property
    def end_timestamp(self) -> pd.Timestamp:
        return _partition_timestamps(self)[-1]


@dataclass(frozen=True)
class SequenceDataSplit:
    """Chronological raw-timeline partitions with embargo accounting."""

    train: SequenceDataPartition
    validation: SequenceDataPartition
    test: SequenceDataPartition
    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    embargo_hours: int
    rows_before_split: int
    excluded_rows: int

    def __post_init__(self) -> None:
        if self.embargo_hours < 0:
            raise ValueError("embargo_hours must be non-negative")
        if self.rows_before_split <= 0 or self.excluded_rows < 0:
            raise ValueError("Invalid sequence split row accounting")
        if self.total_rows + self.excluded_rows != self.rows_before_split:
            raise ValueError("Sequence split rows do not reconcile")
        embargo = pd.Timedelta(hours=self.embargo_hours)
        if self.train.end_timestamp >= self.train_end:
            raise ValueError("Training contains a row at or after train_end")
        if self.validation.start_timestamp < self.train_end + embargo:
            raise ValueError("Validation overlaps the train/validation embargo")
        if self.validation.end_timestamp >= self.validation_end:
            raise ValueError("Validation contains a row at or after validation_end")
        if self.test.start_timestamp < self.validation_end + embargo:
            raise ValueError("Test overlaps the validation/test embargo")

    @property
    def total_rows(self) -> int:
        return self.train.rows + self.validation.rows + self.test.rows


def _partition_timestamps(partition: SequenceDataPartition) -> list[pd.Timestamp]:
    return _metadata_timestamps(partition.metadata)


def _partition_from_positions(
    timeline: SequenceTimeline,
    positions: list[int],
) -> SequenceDataPartition:
    return SequenceDataPartition(
        X=_copy_frame(timeline.X.iloc[positions]),
        y=_copy_series(timeline.y.iloc[positions]),
        metadata=_copy_frame(timeline.metadata.iloc[positions]),
    )


def split_sequence_timeline(
    timeline: SequenceTimeline,
    train_end: datetime | pd.Timestamp,
    validation_end: datetime | pd.Timestamp,
    *,
    embargo_hours: int = 48,
    start_timestamp: datetime | pd.Timestamp | None = None,
    end_timestamp_exclusive: datetime | pd.Timestamp | None = None,
) -> SequenceDataSplit:
    """Split the full feature timeline while retaining target-missing hours."""
    if not isinstance(timeline, SequenceTimeline):
        raise TypeError("timeline must be a SequenceTimeline")
    if (
        isinstance(embargo_hours, bool)
        or not isinstance(embargo_hours, int)
        or embargo_hours < 0
    ):
        raise ValueError("embargo_hours must be a non-negative integer")
    train_boundary = _boundary_timestamp(train_end, "train_end")
    validation_boundary = _boundary_timestamp(validation_end, "validation_end")
    range_start = (
        _boundary_timestamp(start_timestamp, "start_timestamp")
        if start_timestamp is not None
        else None
    )
    range_end = (
        _boundary_timestamp(end_timestamp_exclusive, "end_timestamp_exclusive")
        if end_timestamp_exclusive is not None
        else None
    )
    timestamps = _metadata_timestamps(timeline.metadata)
    _validate_strictly_increasing(timestamps)
    _ensure_same_timezone(
        [
            *timestamps,
            *(
                value
                for value in (
                    range_start,
                    train_boundary,
                    validation_boundary,
                    range_end,
                )
                if value is not None
            ),
        ],
        "Sequence timestamps and split boundaries",
    )
    if train_boundary >= validation_boundary:
        raise ValueError("train_end must precede validation_end")
    if range_start is not None and range_end is not None and range_start >= range_end:
        raise ValueError("start_timestamp must precede end_timestamp_exclusive")
    embargo = pd.Timedelta(hours=embargo_hours)
    positions = {
        "train": [
            i
            for i, ts in enumerate(timestamps)
            if ts < train_boundary
            and (range_start is None or ts >= range_start)
            and (range_end is None or ts < range_end)
        ],
        "validation": [
            i
            for i, ts in enumerate(timestamps)
            if train_boundary + embargo <= ts < validation_boundary
            and (range_start is None or ts >= range_start)
            and (range_end is None or ts < range_end)
        ],
        "test": [
            i
            for i, ts in enumerate(timestamps)
            if ts >= validation_boundary + embargo
            and (range_start is None or ts >= range_start)
            and (range_end is None or ts < range_end)
        ],
    }
    empty = [name for name, rows in positions.items() if not rows]
    if empty:
        raise ValueError(f"Split boundaries produce empty partitions: {empty}")
    used = sum(len(rows) for rows in positions.values())
    return SequenceDataSplit(
        train=_partition_from_positions(timeline, positions["train"]),
        validation=_partition_from_positions(timeline, positions["validation"]),
        test=_partition_from_positions(timeline, positions["test"]),
        train_end=train_boundary,
        validation_end=validation_boundary,
        embargo_hours=embargo_hours,
        rows_before_split=timeline.rows,
        excluded_rows=timeline.rows - used,
    )


@dataclass(frozen=True)
class SequenceDataset:
    """Dense windows, targets, and timestamp/identity provenance for one length."""

    X: np.ndarray
    y: np.ndarray
    target_timestamps: pd.DatetimeIndex
    observation_ids: tuple[str, ...]
    window_timestamps: tuple[tuple[pd.Timestamp, ...], ...]
    window_length: int
    feature_columns: tuple[str, ...] = SEQUENCE_FEATURE_COLUMNS

    def __post_init__(self) -> None:
        if self.window_length not in SEQUENCE_LENGTHS:
            raise ValueError(f"window_length must be one of {SEQUENCE_LENGTHS}")
        if tuple(self.feature_columns) != SEQUENCE_FEATURE_COLUMNS:
            raise ValueError("SequenceDataset has unsafe or reordered features")
        if not isinstance(self.X, np.ndarray) or not isinstance(self.y, np.ndarray):
            raise TypeError("Sequence tensors must be NumPy arrays")
        expected_shape = (len(self.y), self.window_length, len(self.feature_columns))
        if self.X.shape != expected_shape or self.y.ndim != 1:
            raise ValueError("Sequence tensor and target shapes are inconsistent")
        count = len(self.y)
        if not (
            len(self.target_timestamps)
            == len(self.observation_ids)
            == len(self.window_timestamps)
            == count
        ):
            raise ValueError("Sequence targets and timestamp metadata must align")
        if count and (
            not np.isfinite(self.X).all()
            or not np.isfinite(self.y).all()
            or not self.target_timestamps.is_monotonic_increasing
            or self.target_timestamps.has_duplicates
        ):
            raise ValueError("Sequences must be finite with ordered unique targets")
        for target, timestamps in zip(self.target_timestamps, self.window_timestamps):
            if len(timestamps) != self.window_length or timestamps[-1] != target:
                raise ValueError("Window timestamps do not align to their target")
            if any(
                right - left != _ONE_HOUR
                for left, right in zip(timestamps, timestamps[1:])
            ):
                raise ValueError("Sequence windows must be continuous hourly data")

    @property
    def sample_count(self) -> int:
        return len(self.y)


def create_sequences(
    partition: SequenceDataPartition,
    window_length: int,
) -> SequenceDataset:
    """Build same-time target windows wholly inside one split partition."""
    if not isinstance(partition, SequenceDataPartition):
        raise TypeError("partition must be a SequenceDataPartition")
    if window_length not in SEQUENCE_LENGTHS:
        raise ValueError(f"window_length must be one of {SEQUENCE_LENGTHS}")
    timestamps = _partition_timestamps(partition)
    feature_values = partition.X.to_numpy(dtype=np.float64, copy=True)
    target_values = partition.y.to_numpy(dtype=np.float64, na_value=np.nan)
    windows: list[np.ndarray] = []
    targets: list[float] = []
    target_times: list[pd.Timestamp] = []
    window_times: list[tuple[pd.Timestamp, ...]] = []
    for end in range(window_length - 1, len(timestamps)):
        target = target_values[end]
        if not np.isfinite(target):
            continue
        start = end - window_length + 1
        timestamps_for_window = tuple(timestamps[start : end + 1])
        if any(
            right - left != _ONE_HOUR
            for left, right in zip(timestamps_for_window, timestamps_for_window[1:])
        ):
            continue
        window = feature_values[start : end + 1]
        if not np.isfinite(window).all():
            continue
        windows.append(window.copy())
        targets.append(float(target))
        target_times.append(timestamps[end])
        window_times.append(timestamps_for_window)
    tensor = (
        np.stack(windows).astype(np.float64, copy=False)
        if windows
        else np.empty((0, window_length, len(SEQUENCE_FEATURE_COLUMNS)), dtype=np.float64)
    )
    target_array = np.asarray(targets, dtype=np.float64)
    index = pd.DatetimeIndex(target_times)
    identifiers = tuple(timestamp.isoformat() for timestamp in target_times)
    return SequenceDataset(
        X=tensor,
        y=target_array,
        target_timestamps=index,
        observation_ids=identifiers,
        window_timestamps=tuple(window_times),
        window_length=window_length,
    )


@dataclass(frozen=True)
class CommonTestSet:
    """Ordered target set shared by all requested sequence lengths."""

    target_timestamps: pd.DatetimeIndex
    observation_ids: tuple[str, ...]
    y_true: np.ndarray
    positions_by_length: Mapping[int, tuple[int, ...]]

    def __post_init__(self) -> None:
        count = len(self.target_timestamps)
        if count == 0:
            raise ValueError("Common test timestamp set must not be empty")
        if not (
            len(self.observation_ids) == len(self.y_true) == count
        ):
            raise ValueError("Common test targets and identities must align")
        if not np.isfinite(self.y_true).all():
            raise ValueError("Common test targets must be finite")
        if set(self.positions_by_length) != set(SEQUENCE_LENGTHS):
            raise ValueError("Common positions must cover 6, 12, and 24 hour windows")
        if any(len(pos) != count for pos in self.positions_by_length.values()):
            raise ValueError("Common positions must align with timestamps")


def common_test_set(
    sequences_by_length: Mapping[int, SequenceDataset],
) -> CommonTestSet:
    """Intersect valid endpoints and targets for 6h, 12h, and 24h test windows."""
    if not isinstance(sequences_by_length, Mapping) or set(
        sequences_by_length
    ) != set(SEQUENCE_LENGTHS):
        raise ValueError("Provide test sequences for exactly lengths 6, 12, and 24")
    datasets = {length: sequences_by_length[length] for length in SEQUENCE_LENGTHS}
    for length, dataset in datasets.items():
        if not isinstance(dataset, SequenceDataset) or dataset.window_length != length:
            raise TypeError(f"Invalid sequence dataset for {length}-hour window")
    timestamp_sets = [set(dataset.target_timestamps) for dataset in datasets.values()]
    shared = set.intersection(*timestamp_sets)
    reference = datasets[6]
    selected = [
        (position, timestamp)
        for position, timestamp in enumerate(reference.target_timestamps)
        if timestamp in shared
    ]
    if not selected:
        raise ValueError("Sequence lengths have no common valid test timestamps")
    timestamps = pd.DatetimeIndex([timestamp for _, timestamp in selected])
    target_maps = {
        length: {
            timestamp: float(dataset.y[position])
            for position, timestamp in enumerate(dataset.target_timestamps)
        }
        for length, dataset in datasets.items()
    }
    y_true = np.asarray([target_maps[6][timestamp] for timestamp in timestamps])
    for length in SEQUENCE_LENGTHS[1:]:
        other = np.asarray([target_maps[length][timestamp] for timestamp in timestamps])
        if not np.array_equal(y_true, other):
            raise ValueError("Sequence lengths disagree on shared target values")
    positions = {
        length: tuple(
            int(dataset.target_timestamps.get_loc(timestamp))
            for timestamp in timestamps
        )
        for length, dataset in datasets.items()
    }
    return CommonTestSet(
        target_timestamps=timestamps,
        observation_ids=tuple(timestamp.isoformat() for timestamp in timestamps),
        y_true=y_true,
        positions_by_length=positions,
    )


def align_pointwise_predictions(
    predictions: pd.DataFrame,
    common: CommonTestSet,
) -> pd.DataFrame:
    """Reduce pointwise evaluation predictions to the shared sequence test set."""
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame")
    required = {"Date", "Time", "actual", "observation_id"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"predictions must contain {sorted(required)}")
    timestamps = _metadata_timestamps(predictions.loc[:, ["Date", "Time"]])
    if len(set(timestamps)) != len(timestamps):
        raise ValueError("Pointwise prediction timestamps must be unique")
    positions = {timestamp: position for position, timestamp in enumerate(timestamps)}
    missing = [ts for ts in common.target_timestamps if ts not in positions]
    if missing:
        raise ValueError(f"Pointwise predictions lack common timestamps: {missing[:3]}")
    selected_positions = [positions[ts] for ts in common.target_timestamps]
    aligned = predictions.iloc[selected_positions].copy(deep=True)
    actual = pd.to_numeric(aligned["actual"], errors="raise").to_numpy(dtype=np.float64)
    if not np.array_equal(actual, common.y_true):
        raise ValueError("Pointwise actual targets differ on common timestamps")
    if tuple(aligned["observation_id"].tolist()) != common.observation_ids:
        raise ValueError("Pointwise observation identities differ on common timestamps")
    return aligned
