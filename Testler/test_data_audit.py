"""Focused tests for reproducible D0 AirQualityUCI audits."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar.data.audit import (
    SENTINEL,
    analyze_dataframe,
    sha256_file,
    write_reports,
)
from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS


def _source() -> pd.DataFrame:
    rows = 7
    frame = pd.DataFrame(
        {
            "Date": ["01/01/2020"] * rows,
            "Time": [f"{hour:02d}:00:00" for hour in range(rows)],
            **{
                column: [float(index + row + 1) for row in range(rows)]
                for index, column in enumerate(EXPECTED_COLUMNS[2:])
            },
        },
        columns=EXPECTED_COLUMNS,
    )
    frame["C6H6(GT)"] = [1.0, 1.0, 0.5, 0.5, 3.0, SENTINEL, 4.0]
    frame["PT08.S2(NMHC)"] = [10.0, 10.0, 20.0, 20.0, 30.0, SENTINEL, SENTINEL]
    frame["CO(GT)"] = [1.0, 2.0, 2.0, 3.0, 3.0, SENTINEL, 4.0]
    frame["PT08.S1(CO)"] = [100.0, 100.0, 200.0, 200.0, 300.0, SENTINEL, 400.0]
    return frame


def _report(frame: pd.DataFrame | None = None) -> dict:
    return analyze_dataframe(
        _source() if frame is None else frame,
        source_path="Veri_Seti/raw/synthetic.xlsx",
        source_sha256="a" * 64,
        worksheet="AirQualityUCI",
        generated_at="2020-01-01T00:00:00+00:00",
    )


def test_minus_200_is_missing_and_counts_and_percentages_are_correct() -> None:
    report = _report()
    c6 = report["missing_values"]["by_column"]["C6H6(GT)"]
    s2 = report["missing_values"]["by_column"]["PT08.S2(NMHC)"]

    assert c6["sentinel_count"] == 1
    assert c6["sentinel_percent"] == pytest.approx(100 / 7)
    assert c6["actual_nan_count"] == 0
    assert c6["valid_observation_count"] == 6
    assert s2["sentinel_count"] == 2
    assert s2["valid_observation_count"] == 5


def test_actual_nan_is_counted_separately_from_sentinel() -> None:
    frame = _source()
    frame.loc[0, "T"] = float("nan")

    result = _report(frame)["missing_values"]["by_column"]["T"]

    assert result["sentinel_count"] == 0
    assert result["actual_nan_count"] == 1
    assert result["valid_observation_count"] == 6


def test_c6h6_s2_functional_dependency_and_temporal_transitions_are_distinct() -> None:
    result = _report()["relationships"]["c6h6_s2"]

    assert result["jointly_valid_observations"] == 5
    assert result["distinct_reference_values"] == 3
    assert result["distinct_sensor_values"] == 3
    assert result["repeated_sensor_value_groups"] == 2
    assert result["observations_in_repeated_sensor_groups"] == 4
    assert result["each_repeated_sensor_value_maps_to_one_reference_value"] is True
    assert result["repeated_sensor_groups_mapping_to_multiple_reference_values"] == 0
    assert result["adjacent_valid_hourly_transitions"] == 4
    assert result["transitions_where_sensor_increases"] == 2
    assert result["sensor_increases_while_reference_decreases"] == 1


def test_missing_timestamp_overlap_is_computed_from_column_missing_masks() -> None:
    overlap = _report()["missing_values"]["c6h6_s2_timestamp_overlap"]

    assert overlap == {
        "c6h6_missing_timestamps": 1,
        "s2_missing_timestamps": 2,
        "shared_missing_timestamps": 1,
        "missing_only_in_c6h6": 0,
        "missing_only_in_s2": 1,
        "sets_are_identical": False,
    }


def test_missing_overlap_uses_timestamp_sets_not_only_row_positions() -> None:
    frame = _source()
    frame.loc[6, "Time"] = "05:00:00"

    overlap = _report(frame)["missing_values"]["c6h6_s2_timestamp_overlap"]

    assert overlap["c6h6_missing_timestamps"] == 1
    assert overlap["s2_missing_timestamps"] == 1
    assert overlap["shared_missing_timestamps"] == 1
    assert overlap["sets_are_identical"] is True


def test_co_s1_control_reports_correlations_and_repeated_value_mapping() -> None:
    result = _report()["relationships"]["co_s1"]
    reference = np.asarray([1.0, 2.0, 2.0, 3.0, 3.0, 4.0])
    sensor = np.asarray([100.0, 100.0, 200.0, 200.0, 300.0, 400.0])
    expected_pearson = float(np.corrcoef(reference, sensor)[0, 1])
    expected_spearman = float(
        np.corrcoef(pd.Series(reference).rank(), pd.Series(sensor).rank())[0, 1]
    )

    assert result["jointly_valid_observations"] == 6
    assert result["pearson"] == pytest.approx(expected_pearson)
    assert result["spearman"] == pytest.approx(expected_spearman)
    assert result["repeated_sensor_value_groups"] == 2
    assert result["observations_in_repeated_sensor_groups"] == 4
    assert result["repeated_sensor_groups_mapping_to_multiple_reference_values"] == 2
    assert result["each_repeated_sensor_value_maps_to_one_reference_value"] is False


def test_dataset_identity_and_sha256_generation(tmp_path) -> None:
    source_file = tmp_path / "workbook.xlsx"
    source_file.write_bytes(b"synthetic workbook identity")
    expected_hash = hashlib.sha256(source_file.read_bytes()).hexdigest()

    assert sha256_file(source_file) == expected_hash
    report = _report()
    identity = report["dataset_identity"]
    assert report["source"]["path_relative_to_repository"] == (
        "Veri_Seti/raw/synthetic.xlsx"
    )
    assert report["source"]["worksheet"] == "AirQualityUCI"
    assert report["source"]["sha256"] == "a" * 64
    assert identity["row_count"] == 7
    assert identity["column_count"] == 15
    assert identity["first_timestamp"] == "2020-01-01T00:00:00"
    assert identity["last_timestamp"] == "2020-01-01T06:00:00"
    assert identity["modal_timestamp_frequency"] == "0 days 01:00:00"
    assert identity["duplicate_timestamps"] == 0
    assert identity["chronological_order_violations"] == 0


def test_json_and_markdown_reports_are_written(tmp_path) -> None:
    report = _report()
    json_path = tmp_path / "audit.json"
    markdown_path = tmp_path / "audit.md"

    write_reports(report, json_path, markdown_path)

    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# D0 AirQualityUCI Veri Denetimi" in markdown
    assert "C6H6(GT)–PT08.S2(NMHC)" in markdown
    assert "Doğrulanmamış hipotezler" in markdown


def test_analysis_is_deterministic_for_same_input_and_timestamp() -> None:
    frame = _source()

    assert _report(frame) == _report(frame.copy(deep=True))
