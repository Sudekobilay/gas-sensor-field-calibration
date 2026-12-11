"""Tests for target-safe, timestamp-continuous sequence data construction."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.data.sequences import (
    SEQUENCE_FEATURE_COLUMNS,
    SequenceDataPartition,
    align_pointwise_predictions,
    common_test_set,
    create_sequences,
    prepare_sequence_timeline,
    split_sequence_timeline,
)


def _frame(
    count: int,
    *,
    missing_targets: tuple[int, ...] = (),
    gap_after: int | None = None,
    feature_sentinel: int | None = None,
) -> pd.DataFrame:
    base = datetime(2020, 1, 1)
    hours = [i if gap_after is None or i <= gap_after else i + 1 for i in range(count)]
    timestamps = [base + timedelta(hours=value) for value in hours]
    values: dict[str, object] = {
        "Date": [stamp.strftime("%d/%m/%Y") for stamp in timestamps],
        "Time": [stamp.strftime("%H:%M:%S") for stamp in timestamps],
    }
    for position, column in enumerate(EXPECTED_COLUMNS[2:]):
        values[column] = [float(row + position * 100) for row in range(count)]
    target = values["C6H6(GT)"]
    assert isinstance(target, list)
    for row in missing_targets:
        target[row] = -200.0
    if feature_sentinel is not None:
        feature = values["PT08.S1(CO)"]
        assert isinstance(feature, list)
        feature[feature_sentinel] = -200.0
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


def _partition(frame: pd.DataFrame) -> SequenceDataPartition:
    timeline = prepare_sequence_timeline(frame)
    return SequenceDataPartition(
        X=timeline.X,
        y=timeline.y,
        metadata=timeline.metadata,
    )


def test_sequence_timeline_keeps_target_missing_rows_and_sanitizes_sentinel() -> None:
    raw = _frame(12, missing_targets=(5,), feature_sentinel=4)

    timeline = prepare_sequence_timeline(raw)

    assert timeline.rows == 12
    assert timeline.missing_target_rows == 1
    assert pd.isna(timeline.y.iloc[5])
    assert pd.isna(timeline.X["PT08.S1(CO)"].iloc[4])
    assert timeline.X.columns.tolist() == list(SEQUENCE_FEATURE_COLUMNS)
    assert not raw.equals(timeline.X)


@pytest.mark.parametrize(
    "forbidden",
    [
        "PT08.S2(NMHC)",
        "CO(GT)",
        "NMHC(GT)",
        "NOx(GT)",
        "NO2(GT)",
        "C6H6(GT)",
        "C6H6_lag_1",
        "AH",
        "Time",
    ],
)
def test_sequence_timeline_rejects_forbidden_or_unapproved_features(
    forbidden: str,
) -> None:
    with pytest.raises(ValueError, match="Forbidden|exactly match"):
        prepare_sequence_timeline(
            _frame(8),
            feature_columns=("PT08.S1(CO)", forbidden),
        )


def test_only_c6h6_is_supported_as_sequence_target() -> None:
    with pytest.raises(ValueError, match="only target"):
        prepare_sequence_timeline(_frame(8), target_column="CO(GT)")


@pytest.mark.parametrize("length", [6, 12, 24])
def test_window_tensor_shape_alignment_and_target_hour_features(length: int) -> None:
    partition = _partition(_frame(30))

    sequences = create_sequences(partition, length)

    assert sequences.X.shape == (31 - length, length, 6)
    assert sequences.y.shape == (31 - length,)
    assert sequences.window_length == length
    assert sequences.feature_columns == SEQUENCE_FEATURE_COLUMNS
    assert sequences.window_timestamps[0][0] == pd.Timestamp("2020-01-01")
    assert sequences.window_timestamps[0][-1] == pd.Timestamp(
        "2020-01-01 00:00:00"
    ) + pd.Timedelta(hours=length - 1)
    np.testing.assert_array_equal(
        sequences.X[0, -1], partition.X.iloc[length - 1].to_numpy()
    )
    assert sequences.y[0] == partition.y.iloc[length - 1]


def test_missing_target_hour_remains_available_as_sensor_history_only() -> None:
    partition = _partition(_frame(14, missing_targets=(5,)))

    sequences = create_sequences(partition, 6)

    assert pd.Timestamp("2020-01-01 05:00:00") not in sequences.target_timestamps
    row_six = sequences.target_timestamps.get_loc(pd.Timestamp("2020-01-01 06:00:00"))
    assert sequences.window_timestamps[row_six][-2] == pd.Timestamp(
        "2020-01-01 05:00:00"
    )
    assert sequences.X[row_six, -2, 0] == partition.X["PT08.S1(CO)"].iloc[5]


def test_real_timestamp_gap_prevents_windows_from_bridging_the_gap() -> None:
    partition = _partition(_frame(12, gap_after=4))

    sequences = create_sequences(partition, 6)

    assert sequences.sample_count == 2
    assert all(
        right - left == pd.Timedelta(hours=1)
        for window in sequences.window_timestamps
        for left, right in zip(window, window[1:])
    )
    assert all(window[0] >= pd.Timestamp("2020-01-01 06:00:00") for window in sequences.window_timestamps)


def test_split_windows_stay_inside_partitions_and_embargo() -> None:
    timeline = prepare_sequence_timeline(_frame(280))
    train_end = pd.Timestamp("2020-01-03 12:00:00")
    validation_end = pd.Timestamp("2020-01-08 12:00:00")
    split = split_sequence_timeline(
        timeline,
        train_end,
        validation_end,
        embargo_hours=48,
    )

    for name in ("train", "validation", "test"):
        partition = getattr(split, name)
        sequences = create_sequences(partition, 24)
        for window in sequences.window_timestamps:
            assert all(partition.start_timestamp <= ts <= partition.end_timestamp for ts in window)
            assert not any(
                train_end <= ts < train_end + pd.Timedelta(hours=48)
                or validation_end <= ts < validation_end + pd.Timedelta(hours=48)
                for ts in window
            )
    assert split.excluded_rows == 96


def test_common_test_intersection_and_pointwise_prediction_alignment() -> None:
    partition = _partition(_frame(30))
    by_length = {length: create_sequences(partition, length) for length in (6, 12, 24)}

    common = common_test_set(by_length)

    assert len(common.target_timestamps) == 7
    assert common.target_timestamps.is_monotonic_increasing
    np.testing.assert_array_equal(common.y_true, by_length[24].y[-7:])
    for length, positions in common.positions_by_length.items():
        assert len(positions) == 7
        assert [by_length[length].target_timestamps[pos] for pos in positions] == list(
            common.target_timestamps
        )
        assert [by_length[length].observation_ids[pos] for pos in positions] == list(
            common.observation_ids
        )

    timestamps = pd.to_datetime(
        partition.metadata["Date"].astype(str)
        + " "
        + partition.metadata["Time"].astype(str),
        dayfirst=True,
    )
    predictions = pd.DataFrame(
        {
            "Date": partition.metadata["Date"],
            "Time": partition.metadata["Time"],
            "actual": partition.y,
            "predicted": partition.y + 1,
            "observation_id": timestamps.map(lambda value: value.isoformat()),
        }
    )
    aligned = align_pointwise_predictions(predictions, common)
    assert len(aligned) == len(common.target_timestamps)
    assert pd.to_datetime(
        aligned["Date"].astype(str) + " " + aligned["Time"].astype(str),
        dayfirst=True,
    ).tolist() == list(common.target_timestamps)
    np.testing.assert_array_equal(aligned["actual"], common.y_true)
    assert aligned["observation_id"].tolist() == predictions.loc[
        aligned.index, "observation_id"
    ].tolist()

    wrong_actuals = predictions.copy()
    wrong_actuals.loc[aligned.index[0], "actual"] += 1.0
    with pytest.raises(ValueError, match="actual targets differ"):
        align_pointwise_predictions(wrong_actuals, common)

    wrong_ids = predictions.copy()
    wrong_ids.loc[aligned.index[0], "observation_id"] = "wrong-observation"
    with pytest.raises(ValueError, match="identities differ"):
        align_pointwise_predictions(wrong_ids, common)


def test_common_test_rejects_empty_intersection_and_actual_mismatch() -> None:
    short = _partition(_frame(12))
    by_length = {length: create_sequences(short, length) for length in (6, 12, 24)}
    with pytest.raises(ValueError, match="no common"):
        common_test_set(by_length)

    partition = _partition(_frame(30))
    valid = {length: create_sequences(partition, length) for length in (6, 12, 24)}
    valid[12] = type(valid[12])(
        X=valid[12].X,
        y=valid[12].y + 1,
        target_timestamps=valid[12].target_timestamps,
        observation_ids=valid[12].observation_ids,
        window_timestamps=valid[12].window_timestamps,
        window_length=12,
    )
    with pytest.raises(ValueError, match="disagree"):
        common_test_set(valid)


def test_pointwise_alignment_rejects_missing_or_mismatched_targets() -> None:
    partition = _partition(_frame(30))
    by_length = {length: create_sequences(partition, length) for length in (6, 12, 24)}
    common = common_test_set(by_length)
    predictions = pd.DataFrame(
        {
            "Date": ["01/01/2020"],
            "Time": ["00:00:00"],
            "actual": [999.0],
            "observation_id": ["one"],
        }
    )
    with pytest.raises(ValueError, match="lack common timestamps"):
        align_pointwise_predictions(predictions, common)
