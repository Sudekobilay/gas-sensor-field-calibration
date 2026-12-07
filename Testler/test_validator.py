"""AirQualityUCI validator modülü için yapısal ve zamansal kontroller."""

from datetime import date, time

import pandas as pd
import pytest

from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.data.validator import (
    CheckStatus,
    Severity,
    ValidationIssue,
    ValidationReport,
    validate_dataset,
)


def _valid_dataframe(
    rows: int = 4,
    dates: list[object] | None = None,
    times: list[object] | None = None,
) -> pd.DataFrame:
    """Doğrulama testleri için saatlik, şema uyumlu DataFrame üretir."""
    values: dict[str, object] = {
        "Date": dates if dates is not None else ["10/03/2004"] * rows,
        "Time": (
            times
            if times is not None
            else [f"{hour:02d}.00.00" for hour in range(18, 18 + rows)]
        ),
    }
    values.update(
        {
            column: [float(index) for index in range(rows)]
            for column in EXPECTED_COLUMNS[2:]
        }
    )
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


def _check(report: ValidationReport, name: str) -> ValidationIssue:
    """İsme göre rapordaki tek kontrolü bulur."""
    return next(check for check in report.checks if check.name == name)


def test_valid_dataframe_passes_structure_and_time_checks() -> None:
    report = validate_dataset(_valid_dataframe())

    assert report.is_valid
    assert _check(report, "missing_columns").passed
    assert _check(report, "extra_columns").passed
    assert _check(report, "column_order").passed
    assert _check(report, "numeric_dtypes").passed
    assert _check(report, "timestamps_created").passed
    assert _check(report, "chronological_order").passed
    assert _check(report, "chronological_order").status == CheckStatus.PASSED
    assert not report.warnings


def test_missing_extra_and_reordered_columns_are_errors() -> None:
    dataframe = _valid_dataframe().drop(columns=["AH"])
    dataframe["unexpected"] = 1
    dataframe = dataframe[[*reversed(dataframe.columns)]]

    report = validate_dataset(dataframe)

    assert not _check(report, "missing_columns").passed
    assert not _check(report, "extra_columns").passed
    assert not _check(report, "column_order").passed
    assert not report.is_valid


def test_column_order_fails_when_a_column_is_missing_but_remaining_order_matches(
) -> None:
    dataframe = _valid_dataframe().drop(columns=["AH"])

    report = validate_dataset(dataframe)

    issue = _check(report, "column_order")
    assert issue.status == CheckStatus.FAILED
    assert issue.observed == tuple(dataframe.columns)
    assert issue.expected == EXPECTED_COLUMNS


def test_duplicate_column_names_are_reported() -> None:
    dataframe = _valid_dataframe()
    dataframe.columns = [*dataframe.columns[:-1], "T"]

    report = validate_dataset(dataframe)

    assert _check(report, "duplicate_columns").observed == ["T", "T"]
    assert not _check(report, "duplicate_columns").passed


def test_non_numeric_measurement_column_is_reported() -> None:
    dataframe = _valid_dataframe()
    dataframe["CO(GT)"] = ["1", "2", "3", "4"]

    report = validate_dataset(dataframe)

    issue = _check(report, "numeric_dtypes")
    assert not issue.passed
    assert issue.observed["non_numeric"] == [
        {"column": "CO(GT)", "dtype": str(dataframe["CO(GT)"].dtype)}
    ]
    assert _check(report, "infinite_values").status == CheckStatus.SKIPPED


def test_infinite_values_fail_when_numeric_measurement_contains_infinity() -> None:
    dataframe = _valid_dataframe()
    dataframe.loc[1, "CO(GT)"] = float("inf")

    report = validate_dataset(dataframe)

    issue = _check(report, "infinite_values")
    assert issue.status == CheckStatus.FAILED
    assert issue.observed["values"] == [{"column": "CO(GT)", "count": 1}]


def test_invalid_dates_or_times_and_uncreatable_timestamps_are_errors() -> None:
    dataframe = _valid_dataframe()
    dataframe.loc[1, "Time"] = "not-a-time"
    dataframe.loc[2, "Date"] = "not-a-date"

    report = validate_dataset(dataframe)

    assert _check(report, "invalid_date_time").observed == {"invalid_rows": 2}
    assert _check(report, "timestamps_created").status == CheckStatus.FAILED
    assert _check(report, "duplicate_timestamps").status == CheckStatus.SKIPPED
    assert _check(report, "chronological_order").status == CheckStatus.SKIPPED
    assert _check(report, "frequency_gaps").status == CheckStatus.SKIPPED
    assert not report.is_valid

    no_time_columns = dataframe.drop(columns=["Date", "Time"])
    no_timestamp_report = validate_dataset(no_time_columns)
    assert (
        _check(no_timestamp_report, "timestamps_created").status
        == CheckStatus.SKIPPED
    )
    assert (
        _check(no_timestamp_report, "duplicate_timestamps").status
        == CheckStatus.SKIPPED
    )


def test_nan_values_are_reported_as_warnings() -> None:
    dataframe = _valid_dataframe()
    dataframe.loc[0, "CO(GT)"] = float("nan")

    report = validate_dataset(dataframe)

    nan_issue = _check(report, "nan_values.CO(GT)")
    assert nan_issue.severity == Severity.WARNING
    assert nan_issue.observed == {"count": 1, "percent": 25.0, "rows": 4}
    assert _check(report, "infinite_values").status == CheckStatus.PASSED
    assert report.is_valid


def test_uci_missing_code_is_info_with_count_and_percentage() -> None:
    dataframe = _valid_dataframe()
    dataframe.loc[0, "CO(GT)"] = -200

    report = validate_dataset(dataframe)

    issue = _check(report, "uci_missing_code.CO(GT)")
    assert issue.severity == Severity.INFO
    assert issue.observed == {"count": 1, "percent": 25.0, "rows": 4}
    assert issue.passed
    assert report.is_valid


def test_duplicate_timestamps_and_chronological_disorder_are_errors() -> None:
    duplicate_data = _valid_dataframe()
    duplicate_data.loc[1, "Time"] = duplicate_data.loc[0, "Time"]
    duplicate_report = validate_dataset(duplicate_data)
    assert not _check(duplicate_report, "duplicate_timestamps").passed

    reordered_data = _valid_dataframe()
    reordered_data.loc[1, "Time"] = "20.00.00"
    reordered_data.loc[2, "Time"] = "19.00.00"
    reordered_report = validate_dataset(reordered_data)
    assert not _check(reordered_report, "chronological_order").passed


def test_frequency_gaps_and_short_intervals_are_warnings() -> None:
    dataframe = _valid_dataframe(rows=3)
    dataframe["Time"] = ["18.00.00", "20.00.00", "20.30.00"]

    report = validate_dataset(dataframe)

    assert not _check(report, "frequency_gaps").passed
    assert not _check(report, "frequency_short_intervals").passed
    assert _check(report, "frequency_irregularities").passed
    assert report.is_valid
    assert len(report.warnings) == 2


def test_expected_frequency_parameter_changes_interval_validation() -> None:
    report = validate_dataset(_valid_dataframe(), expected_frequency="30min")

    assert not _check(report, "frequency_gaps").passed
    assert report.is_valid


@pytest.mark.parametrize("frequency", ["invalid", "0h", "-1h"])
def test_invalid_expected_frequency_is_rejected(frequency: str) -> None:
    with pytest.raises(ValueError, match="frekans"):
        validate_dataset(_valid_dataframe(), expected_frequency=frequency)


def test_dataframe_is_not_modified() -> None:
    dataframe = _valid_dataframe()
    dataframe.loc[0, "CO(GT)"] = -200
    dataframe.loc[1, "PT08.S1(CO)"] = float("nan")
    original = dataframe.copy(deep=True)

    validate_dataset(dataframe)

    pd.testing.assert_frame_equal(dataframe, original)


def test_report_classifications_are_derived_from_checks() -> None:
    checks = [
        ValidationIssue("bad", Severity.ERROR, False, "error"),
        ValidationIssue("warn", Severity.WARNING, False, "warning"),
        ValidationIssue("info", Severity.INFO, True, "info"),
        ValidationIssue("passed_warning", Severity.WARNING, True, "ok"),
        ValidationIssue(
            "skipped_error",
            Severity.ERROR,
            False,
            "skipped",
            status=CheckStatus.SKIPPED,
        ),
        ValidationIssue(
            "skipped_info",
            Severity.INFO,
            False,
            "skipped",
            status=CheckStatus.SKIPPED,
        ),
    ]
    report = ValidationReport(checks=checks)

    assert report.errors == [checks[0]]
    assert report.warnings == [checks[1]]
    assert report.infos == [checks[2]]
    assert checks[4].status == CheckStatus.SKIPPED
    assert checks[4].passed is False
    assert not report.is_valid
    assert "1 hata" in report.summary
    assert "1 uyarı" in report.summary
    assert "1 bilgi" in report.summary


def test_warning_and_info_alone_do_not_make_report_invalid() -> None:
    report = ValidationReport(
        checks=[
            ValidationIssue("warn", Severity.WARNING, False, "warning"),
            ValidationIssue("info", Severity.INFO, True, "info"),
        ]
    )

    assert report.is_valid


def test_skipped_date_and_time_checks_when_columns_are_missing_or_duplicated() -> None:
    missing = validate_dataset(_valid_dataframe().drop(columns=["Date"]))
    assert _check(missing, "missing_columns").status == CheckStatus.FAILED
    for name in (
        "invalid_date_time",
        "timestamps_created",
        "duplicate_timestamps",
        "chronological_order",
        "frequency_gaps",
        "frequency_short_intervals",
        "frequency_irregularities",
    ):
        assert _check(missing, name).status == CheckStatus.SKIPPED

    for duplicated_name in ("Date", "Time"):
        duplicated = _valid_dataframe()
        duplicated.columns = [*duplicated.columns[:-1], duplicated_name]
        report = validate_dataset(duplicated)
        assert _check(report, "duplicate_columns").status == CheckStatus.FAILED
        assert _check(report, "timestamps_created").status == CheckStatus.SKIPPED
        assert _check(report, "duplicate_timestamps").status == CheckStatus.SKIPPED


@pytest.mark.parametrize(
    "times",
    [
        ["18:00:00", "19:00:00", "20:00:00", "21:00:00"],
        ["18.00.00", "19.00.00", "20.00.00", "21.00.00"],
    ],
)
def test_colon_and_dot_time_formats_are_supported(times: list[str]) -> None:
    report = validate_dataset(_valid_dataframe(times=times))

    assert _check(report, "timestamps_created").status == CheckStatus.PASSED
    assert _check(report, "invalid_date_time").status == CheckStatus.PASSED


def test_text_dates_must_match_air_quality_format_exactly() -> None:
    dataframe = _valid_dataframe(dates=["2004-03-10"] * 4)

    report = validate_dataset(dataframe)

    assert _check(report, "invalid_date_time").status == CheckStatus.FAILED
    assert _check(report, "invalid_date_time").observed == {"invalid_rows": 4}
    assert _check(report, "frequency_gaps").status == CheckStatus.SKIPPED


def test_excel_date_and_datetime_objects_remain_supported() -> None:
    dataframe = _valid_dataframe(
        dates=[
            pd.Timestamp("2004-03-10 00:00:00"),
            date(2004, 3, 10),
            pd.Timestamp("2004-03-10 00:00:00"),
            date(2004, 3, 10),
        ]
    )

    report = validate_dataset(dataframe)

    assert _check(report, "invalid_date_time").status == CheckStatus.PASSED


def test_excel_time_values_are_supported_but_datetime_text_is_not() -> None:
    dataframe = _valid_dataframe(
        rows=5,
        times=[
            time(18, 0),
            pd.Timedelta(19, unit="h"),
            20 / 24,
            pd.Timestamp("1899-12-30 21:00:00"),
            "1900-01-01 21:00:00",
        ]
    )

    report = validate_dataset(dataframe)

    assert _check(report, "invalid_date_time").status == CheckStatus.FAILED
    assert _check(report, "invalid_date_time").observed == {"invalid_rows": 1}
    assert _check(report, "frequency_gaps").status == CheckStatus.SKIPPED


def test_invalid_time_values_are_rejected() -> None:
    report = validate_dataset(
        _valid_dataframe(times=["18:00:00", "24:00:00", "bad", "21.00.00"])
    )

    assert _check(report, "invalid_date_time").observed == {"invalid_rows": 2}
    assert _check(report, "chronological_order").status == CheckStatus.SKIPPED


def test_calendar_day_change_is_combined_correctly() -> None:
    report = validate_dataset(
        _valid_dataframe(
            dates=["10/03/2004", "10/03/2004", "11/03/2004", "11/03/2004"],
            times=["22:00:00", "23:00:00", "00:00:00", "01:00:00"],
        )
    )

    assert _check(report, "chronological_order").status == CheckStatus.PASSED
    assert _check(report, "frequency_gaps").status == CheckStatus.PASSED
    assert _check(report, "frequency_short_intervals").status == CheckStatus.PASSED


def test_duplicate_timestamps_skip_downstream_time_checks() -> None:
    dataframe = _valid_dataframe(
        times=["18.00.00", "18.00.00", "20.00.00", "21.00.00"]
    )
    report = validate_dataset(dataframe)

    assert _check(report, "duplicate_timestamps").status == CheckStatus.FAILED
    assert _check(report, "chronological_order").status == CheckStatus.SKIPPED
    assert _check(report, "frequency_gaps").status == CheckStatus.SKIPPED


def test_reordered_timestamps_skip_frequency_checks() -> None:
    report = validate_dataset(
        _valid_dataframe(times=["18.00.00", "20.00.00", "19.00.00", "21.00.00"])
    )

    assert _check(report, "chronological_order").status == CheckStatus.FAILED
    assert _check(report, "frequency_gaps").status == CheckStatus.SKIPPED


def test_frequency_gaps_short_intervals_and_irregular_intervals_are_distinct() -> None:
    report = validate_dataset(
        _valid_dataframe(
            rows=4,
            times=["18.00.00", "20.00.00", "20.30.00", "23.00.00"],
        )
    )

    assert _check(report, "frequency_gaps").observed == [
        "0 days 02:00:00",
        "0 days 02:30:00",
    ]
    assert _check(report, "frequency_short_intervals").observed == [
        "0 days 00:30:00"
    ]
    assert _check(report, "frequency_irregularities").observed == [
        "0 days 02:30:00"
    ]


@pytest.mark.parametrize("frequency", ["invalid", "0h", "-1h", "ME"])
def test_invalid_or_calendar_frequency_is_rejected(frequency: str) -> None:
    with pytest.raises(ValueError, match="frekans|takvim"):
        validate_dataset(_valid_dataframe(), expected_frequency=frequency)


def test_empty_dataframe_is_invalid_and_reported() -> None:
    report = validate_dataset(_valid_dataframe(rows=0))

    assert _check(report, "non_empty_dataset").status == CheckStatus.FAILED
    assert report.is_valid is False
    assert _check(report, "timestamps_created").status == CheckStatus.SKIPPED


def test_missing_code_is_only_counted_for_numeric_measurement_columns() -> None:
    dataframe = _valid_dataframe()
    dataframe.loc[0, "CO(GT)"] = -200

    report = validate_dataset(dataframe)

    issue = _check(report, "uci_missing_code.CO(GT)")
    assert issue.observed == {"count": 1, "percent": 25.0, "rows": 4}
    assert _check(report, "uci_missing_code.C6H6(GT)").observed == {
        "count": 0,
        "percent": 0.0,
        "rows": 4,
    }
    assert not any(check.name == "uci_missing_code.Date" for check in report.checks)


def test_nan_and_missing_code_are_reported_separately_without_mutation() -> None:
    dataframe = _valid_dataframe()
    dataframe.loc[0, "CO(GT)"] = -200
    dataframe.loc[1, "CO(GT)"] = float("nan")
    original = dataframe.copy(deep=True)

    report = validate_dataset(dataframe)

    assert _check(report, "uci_missing_code.CO(GT)").observed["count"] == 1
    assert _check(report, "nan_values.CO(GT)").observed["count"] == 1
    pd.testing.assert_frame_equal(dataframe, original)


def test_zero_row_dataframe_does_not_divide_by_zero() -> None:
    dataframe = _valid_dataframe(rows=0)

    report = validate_dataset(dataframe)

    assert report.is_valid is False
    assert all(
        check.observed["percent"] == 0.0
        for check in report.checks
        if check.name.startswith("uci_missing_code.")
        and check.status == CheckStatus.PASSED
    )

