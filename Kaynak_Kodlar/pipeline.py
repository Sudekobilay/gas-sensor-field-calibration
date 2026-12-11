"""Thin integration layer for the existing AirQualityUCI data modules."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from .data.d2_protocol import (
    D2_EMBARGO_HOURS,
    D2_FEATURE_COLUMNS,
    D2_IMPUTATION_STRATEGY,
    D2_SCALING,
    D2_TARGET,
    D2_TEST_END,
    D2_TRAIN_END,
    D2_TRAIN_START,
    D2_VALIDATION_END,
)
from .data.loader import dataset_source_metadata, load_dataset
from .data.preparation import PreparedDataset, prepare_dataset
from .data.splitting import DatasetSplit, split_dataset
from .data.validator import ValidationReport, validate_dataset
from .preprocessing.preprocessing import Preprocessor


@dataclass(frozen=True)
class PipelineResult:
    """Outputs from validation, preparation, chronological split and transform."""

    validation_report: ValidationReport
    prepared_dataset: PreparedDataset
    split: DatasetSplit
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    metadata_train: pd.DataFrame
    metadata_validation: pd.DataFrame
    metadata_test: pd.DataFrame
    preprocessor: Preprocessor
    source_relative_path: str | None = None
    source_sha256: str | None = None


def run_pipeline(
    target_column: str,
    train_end: datetime | pd.Timestamp,
    validation_end: datetime | pd.Timestamp,
    imputation_strategy: str,
    *,
    feature_columns: Sequence[str] | None = None,
    allow_c6h6_s2_sensitivity: bool = False,
    embargo_hours: int = 0,
    scaling: str | None = None,
    start_timestamp: datetime | pd.Timestamp | None = None,
    end_timestamp_exclusive: datetime | pd.Timestamp | None = None,
    path: str | Path | None = None,
    sheet_name: str = "AirQualityUCI",
    expected_frequency: str = "1h",
) -> PipelineResult:
    """Load, validate, prepare, split and train-fit preprocessing in order.

    The target, optional feature selection, chronological boundaries and
    preprocessing settings are supplied by the caller. Unspecified features
    use safe sensor/environment defaults, reference gas measurements are never
    features, and C6H6(GT) with PT08.S2 requires explicit sensitivity opt-in.
    ``embargo_hours`` excludes timestamps after each split boundary; zero
    preserves the prior behavior. The input DataFrame is not modified; rows
    are not sorted or removed except for target-missing handling in preparation
    and timestamps excluded by the split embargo.

    Raises:
        ValueError: Validation reports failed errors, or downstream preparation
            or splitting rejects its inputs.
        FileNotFoundError: The requested workbook does not exist.
        TypeError: A downstream module rejects an argument type.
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

    prepared = prepare_dataset(
        dataframe,
        target_column=target_column,
        feature_columns=feature_columns,
        allow_c6h6_s2_sensitivity=allow_c6h6_s2_sensitivity,
    )
    split = split_dataset(
        prepared,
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
    preprocessor.fit(split.train.X)
    X_train = preprocessor.transform(split.train.X)
    X_validation = preprocessor.transform(split.validation.X)
    X_test = preprocessor.transform(split.test.X)

    return PipelineResult(
        validation_report=validation_report,
        prepared_dataset=prepared,
        split=split,
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=split.train.y,
        y_validation=split.validation.y,
        y_test=split.test.y,
        metadata_train=split.train.metadata,
        metadata_validation=split.validation.metadata,
        metadata_test=split.test.metadata,
        preprocessor=preprocessor,
        source_relative_path=source_file["repository_relative_path"],
        source_sha256=source_file["sha256"],
    )


def run_d2_pipeline(
    *,
    path: str | Path | None = None,
    sheet_name: str = "AirQualityUCI",
    expected_frequency: str = "1h",
) -> PipelineResult:
    """Run pointwise preprocessing with the canonical D2 protocol settings."""
    return run_pipeline(
        target_column=D2_TARGET,
        train_end=D2_TRAIN_END,
        validation_end=D2_VALIDATION_END,
        imputation_strategy=D2_IMPUTATION_STRATEGY,
        feature_columns=D2_FEATURE_COLUMNS,
        embargo_hours=D2_EMBARGO_HOURS,
        scaling=D2_SCALING,
        start_timestamp=D2_TRAIN_START,
        end_timestamp_exclusive=D2_TEST_END,
        path=path,
        sheet_name=sheet_name,
        expected_frequency=expected_frequency,
    )
