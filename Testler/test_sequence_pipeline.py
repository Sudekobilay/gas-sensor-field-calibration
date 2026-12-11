"""Integration tests for the separate sequence preprocessing pipeline."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar import pipeline as pointwise_pipeline
from Kaynak_Kodlar import sequence_pipeline
from Kaynak_Kodlar.data.d2_protocol import (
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
from Kaynak_Kodlar.data.loader import (
    EXPECTED_COLUMNS,
    dataset_source_metadata,
    load_dataset,
)
from Kaynak_Kodlar.data.sequences import SEQUENCE_FEATURE_COLUMNS


def _source(rows: int = 220) -> pd.DataFrame:
    start = datetime(2020, 1, 1)
    timestamps = [start + timedelta(hours=hour) for hour in range(rows)]
    values: dict[str, object] = {
        "Date": [stamp.strftime("%d/%m/%Y") for stamp in timestamps],
        "Time": [stamp.strftime("%H:%M:%S") for stamp in timestamps],
    }
    values.update(
        {
            column: [float(hour + position * 100) for hour in range(rows)]
            for position, column in enumerate(EXPECTED_COLUMNS[2:])
        }
    )
    values["C6H6(GT)"][25] = -200.0  # type: ignore[index]
    values["C6H6(GT)"][205] = -200.0  # type: ignore[index]
    values["PT08.S1(CO)"][4] = -200.0  # type: ignore[index]
    values["PT08.S1(CO)"][25] = 1000.0  # may remain sequence history, not fit data
    values["PT08.S1(CO)"][100] = 100_000.0  # validation must not affect fit
    values["PT08.S1(CO)"][200] = 200_000.0  # test must not affect fit
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


@pytest.fixture
def synthetic_source(monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    frame = _source()
    monkeypatch.setattr(sequence_pipeline, "load_dataset", lambda **_: frame)
    return frame


def _run(**overrides: object) -> sequence_pipeline.SequencePipelineResult:
    arguments: dict[str, object] = {
        "train_end": pd.Timestamp("2020-01-03 02:00:00"),
        "validation_end": pd.Timestamp("2020-01-06 00:00:00"),
        "imputation_strategy": "mean",
        "embargo_hours": 48,
        "scaling": "standard",
    }
    arguments.update(overrides)
    return sequence_pipeline.run_sequence_pipeline(**arguments)  # type: ignore[arg-type]


def test_sequence_pipeline_preserves_missing_target_history_and_train_only_fit(
    synthetic_source: pd.DataFrame,
) -> None:
    result = _run()

    assert result.timeline.rows == len(synthetic_source) == 220
    assert result.timeline.missing_target_rows == 2
    assert result.split.train.rows == 50
    assert result.split.validation.rows == 22
    assert result.split.test.rows == 52
    assert result.split.excluded_rows == 96
    assert result.preprocessor.feature_names_in_.tolist() == list(
        SEQUENCE_FEATURE_COLUMNS
    )
    expected_train_mean = np.mean(
        [float(hour + 100) for hour in range(50) if hour not in (4, 25)]
        + [1000.0]
    )
    assert result.preprocessor.imputer_.statistics_[0] == pytest.approx(
        expected_train_mean
    )
    assert result.split.train.y.isna().sum() == 1
    assert result.split.train.X.iloc[25, 0] != 1000.0  # scaled, not dropped
    assert result.train_sequences[6].sample_count == 44
    assert result.train_sequences[12].sample_count == 38
    assert result.train_sequences[24].sample_count == 26
    assert result.test_sequences[6].sample_count == 46
    assert result.test_sequences[12].sample_count == 40
    assert result.test_sequences[24].sample_count == 28
    assert len(result.common_test.target_timestamps) == 28
    assert result.common_test.target_timestamps.isin(
        result.test_sequences[24].target_timestamps
    ).all()


def test_pointwise_and_sequence_preprocessing_fit_on_same_train_targets(
    synthetic_source: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        pointwise_pipeline,
        "load_dataset",
        lambda **_: synthetic_source.copy(deep=True),
    )
    monkeypatch.setattr(
        sequence_pipeline,
        "load_dataset",
        lambda **_: synthetic_source.copy(deep=True),
    )
    source_path = tmp_path / "synthetic-d2.xlsx"
    source_path.write_bytes(b"synthetic workbook marker")
    common = {
        "target_column": D2_TARGET,
        "feature_columns": D2_FEATURE_COLUMNS,
        "train_end": pd.Timestamp("2020-01-03 02:00:00"),
        "validation_end": pd.Timestamp("2020-01-06 00:00:00"),
        "imputation_strategy": D2_IMPUTATION_STRATEGY,
        "embargo_hours": D2_EMBARGO_HOURS,
        "scaling": D2_SCALING,
        "fit_target_valid_only": D2_FIT_TARGET_VALID_ONLY,
        "path": source_path,
    }

    pointwise_arguments = {
        key: value for key, value in common.items()
        if key != "fit_target_valid_only"
    }
    pointwise = pointwise_pipeline.run_pipeline(**pointwise_arguments)
    sequence = sequence_pipeline.run_sequence_pipeline(**common)
    sequence_fit_metadata = sequence.split.train.metadata.loc[
        sequence.split.train.y.notna()
    ]

    pd.testing.assert_frame_equal(
        pointwise.split.train.metadata.reset_index(drop=True),
        sequence_fit_metadata.reset_index(drop=True),
    )
    np.testing.assert_allclose(
        pointwise.preprocessor.imputer_.statistics_,
        sequence.preprocessor.imputer_.statistics_,
    )
    np.testing.assert_allclose(
        pointwise.preprocessor.scaler_.mean_,
        sequence.preprocessor.scaler_.mean_,
    )
    np.testing.assert_allclose(
        pointwise.preprocessor.scaler_.scale_,
        sequence.preprocessor.scaler_.scale_,
    )
    assert sequence.split.train.y.isna().sum() == 1
    assert sequence.train_sequences[6].sample_count == 44


def test_d2_sequence_wrapper_uses_canonical_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def capture(**kwargs: object) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(sequence_pipeline, "run_sequence_pipeline", capture)
    sequence_pipeline.run_d2_sequence_pipeline()

    assert captured == {
        "train_end": D2_TRAIN_END,
        "validation_end": D2_VALIDATION_END,
        "imputation_strategy": D2_IMPUTATION_STRATEGY,
        "target_column": D2_TARGET,
        "feature_columns": D2_FEATURE_COLUMNS,
        "embargo_hours": D2_EMBARGO_HOURS,
        "scaling": D2_SCALING,
        "fit_target_valid_only": D2_FIT_TARGET_VALID_ONLY,
        "start_timestamp": D2_TRAIN_START,
        "end_timestamp_exclusive": D2_TEST_END,
        "path": None,
        "sheet_name": "AirQualityUCI",
        "expected_frequency": "1h",
    }


def test_d2_pointwise_and_sequence_enforce_same_half_open_data_range(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    start = pd.Timestamp("2020-01-01 02:00:00")
    train_end = pd.Timestamp("2020-01-02 00:00:00")
    validation_end = pd.Timestamp("2020-01-05 00:00:00")
    end_exclusive = pd.Timestamp("2020-01-08 00:00:00")
    last_included = end_exclusive - pd.Timedelta(hours=1)
    source = _source()
    source_path = tmp_path / "synthetic-d2-range.xlsx"
    source_path.write_bytes(b"synthetic D2 range source")

    for module in (pointwise_pipeline, sequence_pipeline):
        monkeypatch.setattr(module, "D2_TRAIN_START", start.to_pydatetime())
        monkeypatch.setattr(module, "D2_TRAIN_END", train_end.to_pydatetime())
        monkeypatch.setattr(
            module, "D2_VALIDATION_END", validation_end.to_pydatetime()
        )
        monkeypatch.setattr(module, "D2_TEST_END", end_exclusive.to_pydatetime())
        monkeypatch.setattr(module, "load_dataset", lambda **_: source.copy(deep=True))

    pointwise = pointwise_pipeline.run_d2_pipeline(path=source_path)
    sequence = sequence_pipeline.run_d2_sequence_pipeline(path=source_path)

    pointwise_times = [
        pd.to_datetime(
            part.metadata["Date"] + " " + part.metadata["Time"],
            format="%d/%m/%Y %H:%M:%S",
        )
        for part in (
            pointwise.split.train,
            pointwise.split.validation,
            pointwise.split.test,
        )
    ]
    sequence_times = [
        pd.to_datetime(
            part.metadata["Date"] + " " + part.metadata["Time"],
            format="%d/%m/%Y %H:%M:%S",
        )
        for part in (
            sequence.split.train,
            sequence.split.validation,
            sequence.split.test,
        )
    ]
    for point_times, sequence_part_times in zip(pointwise_times, sequence_times):
        assert point_times.equals(sequence_part_times)
        assert point_times.min() >= start
        assert point_times.max() < end_exclusive

    assert pointwise_times[0].min() == start
    assert pointwise_times[0].max() < train_end
    assert pointwise_times[1].min() >= train_end + pd.Timedelta(hours=48)
    assert pointwise_times[1].max() < validation_end
    assert pointwise_times[2].min() >= validation_end + pd.Timedelta(hours=48)
    assert pointwise_times[2].max() == last_included
    assert sequence.timeline.metadata.shape[0] == len(source)
    for partition in (
        sequence.train_sequences[6],
        sequence.validation_sequences[6],
        sequence.test_sequences[6],
    ):
        assert all(
            start <= timestamp < end_exclusive
            for window in partition.window_timestamps
            for timestamp in window
        )


def test_sequence_pipeline_rejects_unsafe_features(
    synthetic_source: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError, match="Forbidden|exactly match"):
        _run(feature_columns=("PT08.S1(CO)", "PT08.S2(NMHC)"))


def test_sequence_pipeline_carries_source_path_and_sha256(
    synthetic_source: pd.DataFrame,
    tmp_path,
) -> None:
    source = tmp_path / "selected-sequence-source.xlsx"
    source.write_bytes(b"user supplied sequence source")

    result = _run(path=source)
    expected = dataset_source_metadata(source)

    assert result.timeline.rows == len(synthetic_source)
    assert result.source_relative_path == expected["repository_relative_path"]
    assert result.source_sha256 == expected["sha256"]


def test_uci_sequence_pipeline_counts_and_common_test_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sequence_pipeline,
        "load_dataset",
        lambda **kwargs: load_dataset(**kwargs),
    )
    result = sequence_pipeline.run_d2_sequence_pipeline()

    assert result.timeline.rows == 9357
    assert result.timeline.missing_target_rows == 366
    assert [result.split.train.y.notna().sum(), result.split.validation.y.notna().sum(), result.split.test.y.notna().sum()] == [5450, 1384, 2064]
    assert result.split.excluded_rows == 96
    assert [result.train_sequences[length].sample_count for length in (6, 12, 24)] == [
        5445,
        5439,
        5427,
    ]
    assert [
        result.validation_sequences[length].sample_count
        for length in (6, 12, 24)
    ] == [1379, 1373, 1361]
    assert [result.test_sequences[length].sample_count for length in (6, 12, 24)] == [
        2064,
        2064,
        2064,
    ]
    assert len(result.common_test.target_timestamps) == 2064
    assert result.common_test.target_timestamps[0] == pd.Timestamp(
        "2005-01-05 01:00:00"
    )
