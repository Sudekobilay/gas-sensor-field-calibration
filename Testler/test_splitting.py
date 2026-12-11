"""Kronolojik veri bölme modülü için sentetik ve bağımsız testler."""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.data.preparation import PreparedDataset, prepare_dataset
from Kaynak_Kodlar.data.splitting import (
    DatasetPartition,
    DatasetSplit,
    split_dataset,
)
from Kaynak_Kodlar.data.validator import validate_dataset

BASE = pd.Timestamp("2020-01-01 00:00:00")
TRAIN_END = BASE + pd.Timedelta(2, unit="h")
VALIDATION_END = BASE + pd.Timedelta(4, unit="h")
_UNSET = object()


def _hours(value: int) -> pd.Timedelta:
    """Pandas sürümleri arasında açık birimle saat timedelta'sı üretir."""
    return pd.Timedelta(value, unit="h")


def _minutes(value: int) -> pd.Timedelta:
    """Pandas sürümleri arasında açık birimle dakika timedelta'sı üretir."""
    return pd.Timedelta(value, unit="min")


def _metadata_for_hours(
    hours: list[int],
    index: list[int] | None = None,
) -> pd.DataFrame:
    """Saat listesinden Date/Time metadata'sı üretir."""
    timestamps = [BASE + _hours(hour) for hour in hours]
    metadata = pd.DataFrame(
        {
            "Date": [value.strftime("%d/%m/%Y") for value in timestamps],
            "Time": [value.strftime("%H:%M:%S") for value in timestamps],
        },
        index=index,
    )
    return metadata


def _prepared(
    hours: list[int] | None = None,
    index: list[int] | None = None,
    metadata: pd.DataFrame | None = None,
    X: pd.DataFrame | None = None,
    y: pd.Series | None = None,
    output_rows: int | None = None,
) -> PreparedDataset:
    """Testler için minimal PreparedDataset üretir."""
    selected_hours = list(range(6)) if hours is None else hours
    row_count = len(selected_hours)
    selected_index = pd.Index(range(row_count) if index is None else index)
    if metadata is None:
        metadata = _metadata_for_hours(selected_hours, selected_index.tolist())
    if X is None:
        X = pd.DataFrame(
            {"sensor": [float(value) for value in range(row_count)]},
            index=selected_index,
        )
    if y is None:
        y = pd.Series(
            [float(value + 10) for value in range(row_count)],
            index=selected_index,
            name="CO(GT)",
        )
    count = len(X) if output_rows is None else output_rows
    return PreparedDataset(
        X=X,
        y=y,
        metadata=metadata,
        missing_summary=pd.DataFrame(),
        target_column="CO(GT)",
        input_rows=count + 7,
        output_rows=count,
        dropped_target_rows=7,
    )


def _partition(
    hours: list[int] | None = None,
    index: list[int] | None = None,
    *,
    X: object = _UNSET,
    y: object = _UNSET,
    metadata: object = _UNSET,
    start_timestamp: object = _UNSET,
    end_timestamp: object = _UNSET,
) -> DatasetPartition:
    """Saat aralığı için geçerli test bölümü üretir; alanlar değiştirilebilir."""
    selected_hours = [0, 1] if hours is None else hours
    row_count = len(selected_hours)
    selected_index = pd.Index(range(row_count) if index is None else index)
    timestamps = [BASE + _hours(hour) for hour in selected_hours]
    selected_metadata = _metadata_for_hours(selected_hours, selected_index.tolist())
    selected_X = pd.DataFrame(
        {"sensor": [float(value) for value in range(row_count)]},
        index=selected_index,
    )
    selected_y = pd.Series(
        [float(value) for value in range(row_count)],
        index=selected_index,
        name="CO(GT)",
    )
    return DatasetPartition(
        X=selected_X if X is _UNSET else X,
        y=selected_y if y is _UNSET else y,
        metadata=selected_metadata if metadata is _UNSET else metadata,
        start_timestamp=timestamps[0] if start_timestamp is _UNSET else start_timestamp,
        end_timestamp=timestamps[-1] if end_timestamp is _UNSET else end_timestamp,
    )


def _valid_split(**overrides: object) -> DatasetSplit:
    """DatasetSplit testlerinde ortak geçerli üç bölümü oluşturur."""
    values: dict[str, object] = {
        "train": _partition([0, 1]),
        "validation": _partition([2, 3]),
        "test": _partition([4, 5]),
        "train_end": TRAIN_END,
        "validation_end": VALIDATION_END,
        "target_column": "CO(GT)",
        "rows_before_split": 6,
    }
    values.update(overrides)
    return DatasetSplit(**values)  # type: ignore[arg-type]


def _split(prepared: PreparedDataset | None = None) -> DatasetSplit:
    """Varsayılan sentetik veriyi iki açık tarih sınırıyla böler."""
    return split_dataset(
        _prepared() if prepared is None else prepared,
        TRAIN_END,
        VALIDATION_END,
    )


def test_successful_chronological_split_and_partition_ranges() -> None:
    result = _split()

    assert isinstance(result, DatasetSplit)
    assert [
        result.train.row_count,
        result.validation.row_count,
        result.test.row_count,
    ] == [2, 2, 2]
    assert result.train.start_timestamp == BASE
    assert result.train.end_timestamp == BASE + _hours(1)
    assert result.validation.start_timestamp == TRAIN_END
    assert result.validation.end_timestamp == BASE + _hours(3)
    assert result.test.start_timestamp == VALIDATION_END
    assert result.test.end_timestamp == BASE + _hours(5)


def test_cutoff_records_belong_to_validation_and_test_once() -> None:
    result = _split()

    assert result.train.end_timestamp < TRAIN_END
    assert result.validation.start_timestamp == TRAIN_END
    assert result.validation.end_timestamp < VALIDATION_END
    assert result.test.start_timestamp == VALIDATION_END
    assert result.total_rows == 6


def test_embargo_excludes_boundary_intervals_and_keeps_cutoffs_exclusive() -> None:
    prepared = _prepared(hours=list(range(8)))

    result = split_dataset(
        prepared,
        TRAIN_END,
        VALIDATION_END,
        embargo_hours=1,
    )

    assert result.train.metadata["Time"].tolist() == ["00:00:00", "01:00:00"]
    assert result.validation.metadata["Time"].tolist() == ["03:00:00"]
    assert result.test.metadata["Time"].tolist() == [
        "05:00:00",
        "06:00:00",
        "07:00:00",
    ]
    assert result.embargo_hours == 1
    assert result.total_rows == 6
    assert result.excluded_rows == 2


@pytest.mark.parametrize("embargo_hours", [-1, True, 1.5, "48"])
def test_embargo_hours_must_be_a_non_negative_integer(embargo_hours: object) -> None:
    with pytest.raises(ValueError, match="embargo_hours"):
        split_dataset(
            _prepared(),
            TRAIN_END,
            VALIDATION_END,
            embargo_hours=embargo_hours,  # type: ignore[arg-type]
        )


def test_split_preserves_original_indices_including_duplicates() -> None:
    prepared = _prepared(index=[8, 3, 8, 2, 3, 2])

    result = _split(prepared)

    assert result.train.X.index.tolist() == [8, 3]
    assert result.validation.X.index.tolist() == [8, 2]
    assert result.test.X.index.tolist() == [3, 2]
    for partition in (result.train, result.validation, result.test):
        assert partition.X.index.equals(partition.y.index)
        assert partition.X.index.equals(partition.metadata.index)


def test_split_row_counts_use_prepared_rows_not_raw_input_rows() -> None:
    prepared = _prepared()

    result = _split(prepared)

    assert result.rows_before_split == len(prepared.X)
    assert result.rows_before_split == prepared.output_rows
    assert result.rows_before_split != prepared.input_rows
    assert result.total_rows == prepared.output_rows


def test_split_keeps_original_prepared_data_unchanged() -> None:
    prepared = _prepared()
    original_X = prepared.X.copy(deep=True)
    original_y = prepared.y.copy(deep=True)
    original_metadata = prepared.metadata.copy(deep=True)

    _split(prepared)

    pd.testing.assert_frame_equal(prepared.X, original_X)
    pd.testing.assert_series_equal(prepared.y, original_y)
    pd.testing.assert_frame_equal(prepared.metadata, original_metadata)


def test_partition_outputs_are_independent_copies() -> None:
    prepared = _prepared()

    result = _split(prepared)

    for partition in (result.train, result.validation, result.test):
        assert partition.X is not prepared.X
        assert partition.y is not prepared.y
        assert partition.metadata is not prepared.metadata
    assert result.train.X is not result.validation.X
    assert result.validation.X is not result.test.X
    assert result.train.y is not result.validation.y
    assert result.train.metadata is not result.test.metadata


def test_changes_in_one_partition_do_not_reach_source_or_other_partitions() -> None:
    prepared = _prepared()
    result = _split(prepared)

    result.train.X.iloc[0, 0] = -99
    result.train.y.iloc[0] = -99
    result.train.metadata.iloc[0, 0] = "changed"

    assert prepared.X.iloc[0, 0] == 0.0
    assert prepared.y.iloc[0] == 10.0
    assert prepared.metadata.iloc[0, 0] == "01/01/2020"
    assert result.validation.X.iloc[0, 0] == 2.0
    assert result.validation.y.iloc[0] == 12.0
    assert result.validation.metadata.iloc[0, 0] == "01/01/2020"


def test_mutable_object_cells_are_deep_copied_between_partitions() -> None:
    prepared = _prepared(
        X=pd.DataFrame({"payload": [[0], [1], [2], [3], [4], [5]]})
    )
    result = _split(prepared)

    result.train.X.iloc[0, 0].append(99)

    assert prepared.X.iloc[0, 0] == [0]
    assert result.validation.X.iloc[0, 0] == [2]
    assert result.test.X.iloc[0, 0] == [4]


def test_mutable_metadata_objects_are_independent_between_partitions() -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata["payload"] = [[value] for value in range(6)]
    prepared = _prepared(metadata=metadata)

    result = _split(prepared)
    result.train.metadata.iloc[0]["payload"].append(99)

    assert prepared.metadata.iloc[0]["payload"] == [0]
    assert result.validation.metadata.iloc[0]["payload"] == [2]
    assert result.test.metadata.iloc[0]["payload"] == [4]


def test_mutable_objects_in_x_and_metadata_do_not_change_source() -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata["payload"] = [[value] for value in range(6)]
    X = pd.DataFrame({"payload": [[value] for value in range(6)]})
    prepared = _prepared(metadata=metadata, X=X)

    result = _split(prepared)
    result.train.X.iloc[0, 0].append(99)
    result.validation.metadata.iloc[0]["payload"].append(99)

    assert prepared.X.iloc[0, 0] == [0]
    assert prepared.metadata.iloc[2]["payload"] == [2]


def test_mutable_object_changes_do_not_leak_between_partitions() -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata["payload"] = [[value] for value in range(6)]
    X = pd.DataFrame({"payload": [[value] for value in range(6)]})
    result = _split(_prepared(metadata=metadata, X=X))

    result.train.X.iloc[0, 0].append(99)
    result.train.metadata.iloc[0]["payload"].append(99)

    assert result.validation.X.iloc[0, 0] == [2]
    assert result.test.X.iloc[0, 0] == [4]
    assert result.validation.metadata.iloc[0]["payload"] == [2]
    assert result.test.metadata.iloc[0]["payload"] == [4]


def test_rows_are_conserved_without_duplication() -> None:
    prepared = _prepared(index=[1, 1, 2, 2, 3, 3])

    result = _split(prepared)

    output_indices = (
        result.train.X.index.tolist()
        + result.validation.X.index.tolist()
        + result.test.X.index.tolist()
    )
    assert result.total_rows == len(prepared.X)
    assert len(output_indices) == len(prepared.X)
    assert output_indices == prepared.X.index.tolist()


def test_non_observation_cutoffs_are_valid_when_all_partitions_are_nonempty() -> None:
    result = split_dataset(
        _prepared(),
        BASE + _minutes(30),
        BASE + _hours(3) + _minutes(30),
    )

    assert [
        result.train.row_count,
        result.validation.row_count,
        result.test.row_count,
    ] == [1, 3, 2]


@pytest.mark.parametrize("boundary", ["2020-01-01", date(2020, 1, 1), None])
def test_boundary_must_be_datetime_or_timestamp(boundary: object) -> None:
    with pytest.raises(TypeError, match="datetime|Timestamp"):
        split_dataset(_prepared(), boundary, VALIDATION_END)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("train_end", "validation_end"),
    [(TRAIN_END, TRAIN_END), (VALIDATION_END, TRAIN_END)],
)
def test_train_end_must_precede_validation_end(
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> None:
    with pytest.raises(ValueError, match="train_end"):
        split_dataset(_prepared(), train_end, validation_end)


@pytest.mark.parametrize(
    ("train_end", "validation_end"),
    [
            (BASE, BASE + _hours(4)),
            (BASE + _hours(2) + _minutes(30), BASE + _hours(3)),
            (BASE + _hours(2), BASE + _hours(6)),
    ],
)
def test_empty_training_validation_or_test_partition_is_rejected(
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> None:
    with pytest.raises(ValueError, match="boş bölüm"):
        split_dataset(_prepared(), train_end, validation_end)


def test_invalid_metadata_date_is_rejected() -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata.loc[0, "Date"] = "2020-01-01"

    with pytest.raises(ValueError, match="Date"):
        _split(_prepared(metadata=metadata))


def test_invalid_metadata_time_is_rejected() -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata.loc[0, "Time"] = "8:00:00 PM"

    with pytest.raises(ValueError, match="Time"):
        _split(_prepared(metadata=metadata))


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NaT, ""])
def test_missing_date_values_are_rejected(missing: object) -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata["Date"] = metadata["Date"].astype(object)
    metadata.at[0, "Date"] = missing

    with pytest.raises(ValueError, match="Date"):
        _split(_prepared(metadata=metadata))


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NaT, ""])
def test_missing_time_values_are_rejected(missing: object) -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata["Time"] = metadata["Time"].astype(object)
    metadata.at[0, "Time"] = missing

    with pytest.raises(ValueError, match="Time"):
        _split(_prepared(metadata=metadata))


@pytest.mark.parametrize("invalid_value", [123, object()])
def test_unsupported_date_and_time_types_are_rejected(invalid_value: object) -> None:
    date_metadata = _metadata_for_hours(list(range(6)))
    date_metadata["Date"] = date_metadata["Date"].astype(object)
    date_metadata.at[0, "Date"] = invalid_value
    with pytest.raises(TypeError, match="Date"):
        _split(_prepared(metadata=date_metadata))

    time_metadata = _metadata_for_hours(list(range(6)))
    time_metadata["Time"] = time_metadata["Time"].astype(object)
    time_metadata.at[0, "Time"] = invalid_value
    with pytest.raises(TypeError, match="Time"):
        _split(_prepared(metadata=time_metadata))


def test_nonchronological_metadata_is_rejected_without_sorting() -> None:
    metadata = _metadata_for_hours([0, 2, 1, 3, 4, 5])
    prepared = _prepared(hours=[0, 2, 1, 3, 4, 5], metadata=metadata)
    original = metadata.copy(deep=True)

    with pytest.raises(ValueError, match="artan"):
        _split(prepared)
    pd.testing.assert_frame_equal(prepared.metadata, original)


def test_duplicate_timestamps_are_rejected_without_deduplication() -> None:
    metadata = _metadata_for_hours([0, 1, 1, 3, 4, 5])
    prepared = _prepared(hours=[0, 1, 1, 3, 4, 5], metadata=metadata)

    with pytest.raises(ValueError, match="Yinelenen timestamp"):
        _split(prepared)


def test_mismatched_input_indices_are_rejected() -> None:
    prepared = _prepared()
    prepared.y.index = pd.Index([10, 11, 12, 13, 14, 15])

    with pytest.raises(ValueError, match="indeks"):
        _split(prepared)


def test_mismatched_input_row_counts_are_rejected() -> None:
    prepared = _prepared()
    prepared.y = prepared.y.iloc[:-1]

    with pytest.raises(ValueError, match="satır sayıları"):
        _split(prepared)


@pytest.mark.parametrize("missing_column", ["Date", "Time"])
def test_missing_date_or_time_metadata_column_is_rejected(missing_column: str) -> None:
    metadata = _metadata_for_hours(list(range(6))).drop(columns=[missing_column])

    with pytest.raises(ValueError, match=missing_column):
        _split(_prepared(metadata=metadata))


def test_wrong_prepared_dataset_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="PreparedDataset"):
        split_dataset({}, TRAIN_END, VALIDATION_END)  # type: ignore[arg-type]


def test_prepared_output_rows_must_match_x_rows() -> None:
    prepared = _prepared(output_rows=5)

    with pytest.raises(ValueError, match="output_rows"):
        _split(prepared)


def test_date_and_time_object_formats_are_supported_without_mutation() -> None:
    date_values = [
        datetime(2020, 1, 1, 15, 30),
        date(2020, 1, 1),
        pd.Timestamp("2020-01-01 12:00:00"),
        "01/01/2020",
        datetime(2020, 1, 1),
        date(2020, 1, 1),
    ]
    time_values = [
        "00:00:00",
        "01.00.00",
        time(2, 0),
        datetime(1999, 1, 1, 3, 0),
        pd.Timestamp("1998-01-01 04:00:00"),
        "05:00:00",
    ]
    metadata = pd.DataFrame({"Date": date_values, "Time": time_values})
    original = metadata.copy(deep=True)

    result = _split(_prepared(metadata=metadata))

    assert result.train.start_timestamp == BASE
    assert result.test.end_timestamp == BASE + _hours(5)
    pd.testing.assert_frame_equal(metadata, original)


def test_timestamp_time_zone_must_be_consistent_within_data() -> None:
    utc = timezone.utc
    dates = [datetime(2020, 1, 1, tzinfo=utc)] * 3 + [
        datetime(2020, 1, 1),
        datetime(2020, 1, 1),
        datetime(2020, 1, 1),
    ]
    metadata = pd.DataFrame(
        {"Date": dates, "Time": [f"{hour:02d}:00:00" for hour in range(6)]}
    )

    with pytest.raises(ValueError, match="saat dilim"):
        _split(_prepared(metadata=metadata))


def test_boundaries_must_have_matching_time_zone_status() -> None:
    aware_train_end = pd.Timestamp("2020-01-01 02:00:00", tz="UTC")

    with pytest.raises(ValueError, match="saat dilim"):
        split_dataset(_prepared(), aware_train_end, VALIDATION_END)


def test_data_and_boundary_time_zones_must_match() -> None:
    utc = timezone.utc
    dates = [datetime(2020, 1, 1, tzinfo=utc)] * 6
    metadata = pd.DataFrame(
        {
            "Date": dates,
            "Time": [time(hour, tzinfo=utc) for hour in range(6)],
        }
    )

    with pytest.raises(ValueError, match="saat dilimi"):
        split_dataset(_prepared(metadata=metadata), TRAIN_END, VALIDATION_END)


def test_aware_data_and_matching_aware_boundaries_split_successfully() -> None:
    utc = timezone.utc
    dates = [datetime(2020, 1, 1, tzinfo=utc)] * 6
    metadata = pd.DataFrame(
        {
            "Date": dates,
            "Time": [time(hour, tzinfo=utc) for hour in range(6)],
        }
    )
    prepared = _prepared(metadata=metadata)

    result = split_dataset(
        prepared,
        datetime(2020, 1, 1, 2, tzinfo=utc),
        pd.Timestamp("2020-01-01 04:00:00", tz="UTC"),
    )

    assert result.total_rows == 6
    assert result.train.end_timestamp.tzinfo is not None


def test_split_rejects_date_time_timezone_mismatch_within_one_row() -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata["Date"] = metadata["Date"].astype(object)
    metadata["Time"] = metadata["Time"].astype(object)
    metadata.at[0, "Date"] = datetime(
        2020, 1, 1, tzinfo=timezone(timedelta(hours=3))
    )
    metadata.at[0, "Time"] = time(0, tzinfo=timezone.utc)

    with pytest.raises(ValueError, match="Date ve Time saat dilimleri"):
        _split(_prepared(metadata=metadata))


@pytest.mark.parametrize(
    ("date_timezone", "time_timezone"),
    [(timezone.utc, None), (None, timezone.utc)],
)
def test_split_rejects_date_time_awareness_mismatch(
    date_timezone: timezone | None, time_timezone: timezone | None
) -> None:
    metadata = _metadata_for_hours(list(range(6)))
    metadata["Date"] = metadata["Date"].astype(object)
    metadata["Time"] = metadata["Time"].astype(object)
    metadata.at[0, "Date"] = datetime(2020, 1, 1, tzinfo=date_timezone)
    metadata.at[0, "Time"] = time(0, tzinfo=time_timezone)

    with pytest.raises(ValueError, match="Date ve Time saat dilimi durumu"):
        _split(_prepared(metadata=metadata))


def test_distinct_zoneinfo_instances_for_same_zone_are_compatible() -> None:
    date_zone = ZoneInfo.no_cache("UTC")
    time_zone = ZoneInfo.no_cache("UTC")
    metadata = pd.DataFrame(
        {
            "Date": [datetime(2020, 1, 1, tzinfo=date_zone)] * 6,
            "Time": [time(hour, tzinfo=time_zone) for hour in range(6)],
        }
    )
    prepared = _prepared(metadata=metadata)

    result = split_dataset(
        prepared,
        datetime(2020, 1, 1, 2, tzinfo=ZoneInfo.no_cache("UTC")),
        datetime(2020, 1, 1, 4, tzinfo=ZoneInfo.no_cache("UTC")),
    )

    assert result.total_rows == 6


def test_pytz_timezone_objects_are_rejected() -> None:
    pytz = pytest.importorskip("pytz")
    zone = pytz.timezone("UTC")
    metadata = pd.DataFrame(
        {
            "Date": [zone.localize(datetime(2020, 1, 1))] * 6,
            "Time": [
                zone.localize(datetime(2020, 1, 1, hour)).timetz()
                for hour in range(6)
            ],
        }
    )

    with pytest.raises(ValueError, match="pytz.*desteklenmiyor"):
        _split(_prepared(metadata=metadata))


def test_split_rejects_different_named_timezones_with_same_current_offset() -> None:
    metadata = pd.DataFrame(
        {
            "Date": [datetime(2020, 1, 1, tzinfo=ZoneInfo("UTC"))] * 6,
                    "Time": [
                        time(hour, tzinfo=ZoneInfo("Africa/Abidjan"))
                        for hour in range(6)
                    ],
        }
    )

    with pytest.raises(ValueError, match="Date ve Time saat dilimleri"):
        _split(_prepared(metadata=metadata))


@pytest.mark.parametrize(
    "field,value",
    [
        ("X", []),
        ("y", []),
        ("metadata", []),
    ],
)
def test_partition_field_types_are_validated(field: str, value: object) -> None:
    with pytest.raises(TypeError):
        _partition(**{field: value})  # type: ignore[arg-type]


def test_partition_requires_matching_row_counts() -> None:
    with pytest.raises(ValueError, match="satır sayıları"):
        _partition(y=pd.Series([1.0]))


def test_partition_requires_matching_indices() -> None:
    with pytest.raises(ValueError, match="indeks"):
        _partition(y=pd.Series([0.0, 1.0], index=[9, 10]))


def test_partition_cannot_be_empty() -> None:
    metadata = pd.DataFrame(columns=["Date", "Time"])
    X = pd.DataFrame(index=pd.Index([], dtype="int64"))
    y = pd.Series(index=pd.Index([], dtype="int64"), dtype="float64")

    with pytest.raises(ValueError, match="boş"):
        _partition(X=X, y=y, metadata=metadata)


@pytest.mark.parametrize("missing_column", ["Date", "Time"])
def test_partition_requires_date_and_time_columns(missing_column: str) -> None:
    metadata = _metadata_for_hours([0, 1]).drop(columns=[missing_column])

    with pytest.raises(ValueError, match=missing_column):
        _partition(metadata=metadata)


def test_partition_rejects_invalid_start_or_end_timestamp() -> None:
    with pytest.raises(TypeError, match="start_timestamp"):
        _partition(start_timestamp="2020-01-01")

    with pytest.raises(ValueError, match="end_timestamp"):
        _partition(end_timestamp=pd.NaT)


def test_partition_rejects_start_after_end() -> None:
    with pytest.raises(ValueError, match="büyük olamaz"):
        _partition(
            start_timestamp=BASE + _hours(2),
            end_timestamp=BASE,
        )


def test_partition_endpoints_must_match_metadata_endpoints() -> None:
    with pytest.raises(ValueError, match="eşleşmelidir"):
        _partition(end_timestamp=BASE + _hours(2))


def test_partition_metadata_must_be_strictly_increasing() -> None:
    with pytest.raises(ValueError, match="artan sırada"):
        _partition(hours=[0, 2, 1])


def test_partition_rejects_repeated_timestamps() -> None:
    with pytest.raises(ValueError, match="Yinelenen timestamp"):
        _partition(hours=[0, 0])


def test_dataset_split_requires_partition_instances() -> None:
    with pytest.raises(TypeError, match="train"):
        _valid_split(train=None)


def test_dataset_split_rejects_invalid_boundary_types_and_order() -> None:
    with pytest.raises(TypeError, match="train_end"):
        _valid_split(train_end="2020-01-01")

    with pytest.raises(ValueError, match="küçük olmalıdır"):
        _valid_split(train_end=VALIDATION_END, validation_end=TRAIN_END)


def test_dataset_split_rejects_equal_boundaries() -> None:
    with pytest.raises(ValueError, match="küçük olmalıdır"):
        _valid_split(validation_end=TRAIN_END)


@pytest.mark.parametrize("target_column", ["", "   ", None])
def test_dataset_split_requires_nonempty_target_name(target_column: object) -> None:
    with pytest.raises(ValueError, match="target_column"):
        _valid_split(target_column=target_column)


@pytest.mark.parametrize("rows", [0, -1, 2.5, True, "6"])
def test_dataset_split_requires_positive_non_boolean_integer_rows(
    rows: object,
) -> None:
    with pytest.raises(ValueError, match="rows_before_split"):
        _valid_split(rows_before_split=rows)


def test_dataset_split_row_total_must_match_rows_before_split() -> None:
    with pytest.raises(ValueError, match="eşleşmiyor"):
        _valid_split(rows_before_split=7)


def test_dataset_split_rejects_partition_dates_inconsistent_with_boundaries() -> None:
    with pytest.raises(ValueError, match="Training bitişi"):
        _valid_split(train_end=BASE + _hours(1))

    with pytest.raises(ValueError, match="Validation bitişi"):
        _valid_split(validation_end=BASE + _hours(2) + _minutes(30))

    with pytest.raises(ValueError, match="Test başlangıcı"):
        _valid_split(validation_end=BASE + _hours(5))


def test_dataset_split_rejects_validation_start_before_train_boundary() -> None:
    with pytest.raises(ValueError, match="Validation başlangıcı"):
        _valid_split(
            train_end=BASE + _hours(3),
            validation_end=BASE + _hours(3) + _minutes(30),
        )


def test_dataset_split_rejects_mixed_time_zones_across_partitions() -> None:
    aware_partition = _partition(
        [2, 3],
        metadata=pd.DataFrame(
            {
                "Date": [datetime(2020, 1, 1, tzinfo=timezone.utc)] * 2,
                "Time": [
                    time(2, tzinfo=timezone.utc),
                    time(3, tzinfo=timezone.utc),
                ],
            }
        ),
        start_timestamp=pd.Timestamp("2020-01-01 02:00:00", tz="UTC"),
        end_timestamp=pd.Timestamp("2020-01-01 03:00:00", tz="UTC"),
    )

    with pytest.raises(ValueError, match="saat dilimi"):
        _valid_split(validation=aware_partition)


@pytest.mark.parametrize(
    ("middle_time", "fractional_nanoseconds"),
    [
        ("01:00:00", 0),
        ("01.00.00", 0),
        ("01:00:00.125", 125_000_000),
        ("01.00.00.125000001", 125_000_001),
        (time(1, 0), 0),
        (pd.Timedelta(hours=1), 0),
        (pd.Timedelta(hours=1, nanoseconds=1), 1),
        (1 / 24, 2),
        (pd.Timestamp("1899-12-30 01:00:00"), 0),
    ],
)
def test_validator_accepted_time_values_are_split_consistently(
    middle_time: object,
    fractional_nanoseconds: int,
) -> None:
    time_values = ["00:00:00", middle_time, "02:00:00"]
    data: dict[str, object] = {
        "Date": ["01/01/2020"] * 3,
        "Time": time_values,
    }
    data.update({column: [1.0, 2.0, 3.0] for column in EXPECTED_COLUMNS[2:]})
    dataframe = pd.DataFrame(data, columns=EXPECTED_COLUMNS)

    report = validate_dataset(dataframe)
    assert report.is_valid

    prepared = prepare_dataset(
        dataframe,
        target_column="CO(GT)",
        feature_columns=["PT08.S1(CO)"],
    )
    split = split_dataset(
        prepared,
        BASE + pd.Timedelta(minutes=30),
        BASE + pd.Timedelta(hours=1, minutes=30),
    )

    assert (split.train.row_count, split.validation.row_count, split.test.row_count) == (
        1,
        1,
        1,
    )
    expected_timestamp = BASE + _hours(1) + pd.Timedelta(
        fractional_nanoseconds, unit="ns"
    )
    assert split.validation.start_timestamp == expected_timestamp


@pytest.mark.parametrize(
    "invalid_time",
    [
        None,
        pd.NaT,
        float("nan"),
        "not-a-time",
        "24:00:00",
        "01:60:00",
        pd.Timedelta(days=1),
        1.0,
        -0.1,
    ],
)
def test_validator_and_splitter_reject_the_same_invalid_time_values(
    invalid_time: object,
) -> None:
    time_values = ["00:00:00", invalid_time, "02:00:00"]
    data: dict[str, object] = {
        "Date": ["01/01/2020"] * 3,
        "Time": time_values,
    }
    data.update({column: [1.0, 2.0, 3.0] for column in EXPECTED_COLUMNS[2:]})
    dataframe = pd.DataFrame(data, columns=EXPECTED_COLUMNS)

    report = validate_dataset(dataframe)
    invalid_check = next(
        check for check in report.checks if check.name == "invalid_date_time"
    )
    assert invalid_check.status.value == "FAILED"

    prepared = prepare_dataset(
        dataframe,
        target_column="CO(GT)",
        feature_columns=["PT08.S1(CO)"],
    )
    with pytest.raises((TypeError, ValueError), match="Time"):
        split_dataset(
            prepared,
            BASE + pd.Timedelta(minutes=30),
            BASE + pd.Timedelta(hours=1, minutes=30),
        )

