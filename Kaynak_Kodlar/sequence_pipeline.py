"""Train-only preprocessing and sequence preparation for the UCI protocol."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import pandas as pd

from .data.d2_protocol import (
    D2_EMBARGO_HOURS,
    D2_FEATURE_COLUMNS,
    D2_FIT_TARGET_VALID_ONLY,
    D2_IMPUTATION_STRATEGY,
    D2_SCALING,
    D2_TARGET,
    D2_TEST_END,
    D2_TRAIN_END,
    D2_TRAIN_START,
    D2_VALIDATION_END,
)
from .data.loader import dataset_source_metadata, load_dataset
from .data.sequences import (
    SEQUENCE_LENGTHS,
    SEQUENCE_TARGET,
    CommonTestSet,
    SequenceDataPartition,
    SequenceDataset,
    SequenceDataSplit,
    SequenceTimeline,
    common_test_set,
    create_sequences,
    prepare_sequence_timeline,
    split_sequence_timeline,
)
from .data.splitting import _metadata_timestamps
from .data.validator import ValidationReport, validate_dataset
from .evaluation import _observation_ids
from .preprocessing.preprocessing import Preprocessor


@dataclass(frozen=True)
class SequencePipelineResult:
    """Preprocessed split timelines and aligned sequence datasets, without models."""

    validation_report: ValidationReport
    timeline: SequenceTimeline
    split: SequenceDataSplit
    train_sequences: dict[int, SequenceDataset]
    validation_sequences: dict[int, SequenceDataset]
    test_sequences: dict[int, SequenceDataset]
    common_test: CommonTestSet
    preprocessor: Preprocessor
    source_relative_path: str | None = None
    source_sha256: str | None = None


def _transform_partition(
    partition: SequenceDataPartition,
    preprocessor: Preprocessor,
) -> SequenceDataPartition:
    """Apply train-fitted preprocessing without changing labels or metadata."""
    return SequenceDataPartition(
        X=preprocessor.transform(partition.X),
        y=partition.y.copy(deep=True),
        metadata=partition.metadata.copy(deep=True),
    )


def run_sequence_pipeline(
    train_end: datetime | pd.Timestamp,
    validation_end: datetime | pd.Timestamp,
    imputation_strategy: str,
    *,
    target_column: str = SEQUENCE_TARGET,
    feature_columns: Sequence[str] | None = None,
    embargo_hours: int = D2_EMBARGO_HOURS,
    scaling: str | None = None,
    fit_target_valid_only: bool = False,
    start_timestamp: datetime | pd.Timestamp | None = None,
    end_timestamp_exclusive: datetime | pd.Timestamp | None = None,
    path: str | Path | None = None,
    sheet_name: str = "AirQualityUCI",
    expected_frequency: str = "1h",
) -> SequencePipelineResult:
    """Build isolated 6h/12h/24h datasets from the complete raw feature timeline.

    Missing target rows remain in the sensor timeline and can occur inside a
    later history window. By default, preprocessing is fit on all training
    sensor rows; ``fit_target_valid_only`` restricts fitting to target-valid
    training timestamps. Every partition row is transformed afterward.
    """
    source_file = dataset_source_metadata(path)
    dataframe = load_dataset(path=path, sheet_name=sheet_name)
    validation_report = validate_dataset(
        dataframe,
        expected_frequency=expected_frequency,
    )
    if not validation_report.is_valid:
        failed_checks = [issue.name for issue in validation_report.errors]
        raise ValueError(
            "Dataset validation failed: "
            f"{validation_report.summary}; failed checks: {failed_checks}"
        )

    timeline = prepare_sequence_timeline(
        dataframe,
        target_column=target_column,
        feature_columns=feature_columns,
    )
    raw_split = split_sequence_timeline(
        timeline,
        train_end=train_end,
        validation_end=validation_end,
        embargo_hours=embargo_hours,
        start_timestamp=start_timestamp,
        end_timestamp_exclusive=end_timestamp_exclusive,
    )

    preprocessor = Preprocessor(
        imputation_strategy=imputation_strategy,
        scaling=scaling,
    )
    if not isinstance(fit_target_valid_only, bool):
        raise TypeError("fit_target_valid_only must be a boolean")
    fit_X = raw_split.train.X
    if fit_target_valid_only:
        fit_X = fit_X.loc[raw_split.train.y.notna()]
        if fit_X.empty:
            raise ValueError(
                "No target-valid training timestamps are available to fit preprocessing"
            )
    preprocessor.fit(fit_X)
    split = SequenceDataSplit(
        train=_transform_partition(raw_split.train, preprocessor),
        validation=_transform_partition(raw_split.validation, preprocessor),
        test=_transform_partition(raw_split.test, preprocessor),
        train_end=raw_split.train_end,
        validation_end=raw_split.validation_end,
        embargo_hours=raw_split.embargo_hours,
        rows_before_split=raw_split.rows_before_split,
        excluded_rows=raw_split.excluded_rows,
    )

    sequence_sets = {
        name: {
            length: create_sequences(getattr(split, name), length)
            for length in SEQUENCE_LENGTHS
        }
        for name in ("train", "validation", "test")
    }
    shared_test = common_test_set(sequence_sets["test"])
    test_timestamps = _metadata_timestamps(split.test.metadata)
    positions_by_timestamp = {
        timestamp: position for position, timestamp in enumerate(test_timestamps)
    }
    common_positions = [
        positions_by_timestamp[timestamp]
        for timestamp in shared_test.target_timestamps
    ]
    common_metadata = split.test.metadata.iloc[common_positions]
    metadata_values = {
        str(column): common_metadata.iloc[:, position].to_numpy(copy=True)
        for position, column in enumerate(common_metadata.columns)
    }
    shared_test = replace(
        shared_test,
        observation_ids=tuple(
            _observation_ids(
                [split.test.X.index[position] for position in common_positions],
                metadata_values,
                shared_test.y_true.tolist(),
            )
        ),
    )
    return SequencePipelineResult(
        validation_report=validation_report,
        timeline=timeline,
        split=split,
        train_sequences=sequence_sets["train"],
        validation_sequences=sequence_sets["validation"],
        test_sequences=sequence_sets["test"],
        common_test=shared_test,
        preprocessor=preprocessor,
        source_relative_path=source_file["repository_relative_path"],
        source_sha256=source_file["sha256"],
    )


def run_d2_sequence_pipeline(
    *,
    path: str | Path | None = None,
    sheet_name: str = "AirQualityUCI",
    expected_frequency: str = "1h",
) -> SequencePipelineResult:
    """Run sequence preparation with the canonical D2 protocol settings."""
    return run_sequence_pipeline(
        train_end=D2_TRAIN_END,
        validation_end=D2_VALIDATION_END,
        imputation_strategy=D2_IMPUTATION_STRATEGY,
        target_column=D2_TARGET,
        feature_columns=D2_FEATURE_COLUMNS,
        embargo_hours=D2_EMBARGO_HOURS,
        scaling=D2_SCALING,
        fit_target_valid_only=D2_FIT_TARGET_VALID_ONLY,
        start_timestamp=D2_TRAIN_START,
        end_timestamp_exclusive=D2_TEST_END,
        path=path,
        sheet_name=sheet_name,
        expected_frequency=expected_frequency,
    )
