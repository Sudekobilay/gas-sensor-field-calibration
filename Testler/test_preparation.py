"""AirQualityUCI preparation modülü için hedefli testler."""

import pandas as pd
import pytest

from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.data.preparation import PreparedDataset, prepare_dataset

MEASUREMENTS = EXPECTED_COLUMNS[2:]


def _dataframe(rows: int = 5) -> pd.DataFrame:
    """Hazırlama testleri için tam şemalı küçük ham veri üretir."""
    values: dict[str, object] = {
        "Date": ["10/03/2004"] * rows,
        "Time": [f"{hour:02d}.00.00" for hour in range(10, 10 + rows)],
    }
    values.update(
        {
            column: [float(row + 1) for row in range(rows)]
            for column in MEASUREMENTS
        }
    )
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


def test_prepare_with_co_target_and_safe_default_features() -> None:
    dataframe = _dataframe()

    result = prepare_dataset(dataframe, "CO(GT)")

    assert isinstance(result, PreparedDataset)
    assert result.target_column == "CO(GT)"
    assert result.X.columns.tolist() == [
        "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)",
        "PT08.S5(O3)", "T", "RH", "AH",
    ]
    assert "CO(GT)" not in result.X
    assert result.y.name == "CO(GT)"


def test_prepare_with_c6h6_target() -> None:
    result = prepare_dataset(_dataframe(), "C6H6(GT)")

    assert result.target_column == "C6H6(GT)"
    assert "C6H6(GT)" not in result.X
    assert "PT08.S2(NMHC)" not in result.X
    assert not set(["CO(GT)", "NMHC(GT)", "NOx(GT)", "NO2(GT)"]) & set(result.X)


@pytest.mark.parametrize("reference", ["CO(GT)", "NMHC(GT)", "NOx(GT)", "NO2(GT)"])
def test_reference_gas_features_are_rejected(reference: str) -> None:
    with pytest.raises(ValueError, match="Reference gas measurements"):
        prepare_dataset(_dataframe(), "C6H6(GT)", ["PT08.S1(CO)", reference])


def test_c6h6_s2_requires_explicit_sensitivity_opt_in() -> None:
    with pytest.raises(ValueError, match="controlled sensitivity"):
        prepare_dataset(_dataframe(), "C6H6(GT)", ["PT08.S2(NMHC)", "T"])

    result = prepare_dataset(
        _dataframe(), "C6H6(GT)", ["PT08.S2(NMHC)", "T"],
        allow_c6h6_s2_sensitivity=True,
    )
    assert result.X.columns.tolist() == ["PT08.S2(NMHC)", "T"]
    assert result.experiment_type == "c6h6_s2_sensitivity"


def test_sensitivity_opt_in_requires_s2_and_c6h6_target() -> None:
    with pytest.raises(ValueError, match="explicit PT08.S2"):
        prepare_dataset(
            _dataframe(), "C6H6(GT)", ["PT08.S1(CO)"],
            allow_c6h6_s2_sensitivity=True,
        )
    with pytest.raises(ValueError, match="requires target C6H6"):
        prepare_dataset(
            _dataframe(), "CO(GT)", ["PT08.S1(CO)"],
            allow_c6h6_s2_sensitivity=True,
        )


def test_default_feature_selection_is_marked_as_primary() -> None:
    result = prepare_dataset(_dataframe(), "C6H6(GT)")

    assert result.experiment_type == "primary"


def test_custom_features_and_order_are_preserved() -> None:
    features = ["RH", "PT08.S1(CO)", "T"]

    result = prepare_dataset(_dataframe(), "CO(GT)", feature_columns=features)

    assert result.X.columns.tolist() == features


@pytest.mark.parametrize("features", [[], ()])
def test_empty_feature_list_is_rejected(features: list[str] | tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="boş olamaz"):
        prepare_dataset(_dataframe(), "CO(GT)", features)


@pytest.mark.parametrize("target", ["unknown", "Date", "Time"])
def test_invalid_target_is_rejected(target: str) -> None:
    with pytest.raises(ValueError, match="target_column"):
        prepare_dataset(_dataframe(), target)


def test_non_string_target_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="target_column"):
        prepare_dataset(_dataframe(), 123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "features",
    [
        ["not-a-column"],
        ["Date"],
        ["Time"],
        ["CO(GT)"],
        ["RH", "RH"],
    ],
)
def test_invalid_or_repeated_features_are_rejected(features: list[str]) -> None:
    with pytest.raises(ValueError):
        prepare_dataset(_dataframe(), "CO(GT)", features)


@pytest.mark.parametrize("features", ["RH", {"RH"}, 42, ["RH", 1]])
def test_invalid_feature_columns_types_are_rejected(features: object) -> None:
    expected_error = TypeError
    with pytest.raises(expected_error):
        prepare_dataset(_dataframe(), "CO(GT)", features)  # type: ignore[arg-type]


def test_sentinel_becomes_nan_only_in_measurements() -> None:
    dataframe = _dataframe()
    dataframe["Date"] = dataframe["Date"].astype(object)
    dataframe["Time"] = dataframe["Time"].astype(object)
    dataframe.loc[0, "PT08.S1(CO)"] = -200
    dataframe.loc[0, "Date"] = -200
    dataframe.loc[0, "Time"] = -200

    result = prepare_dataset(dataframe, "CO(GT)")

    assert pd.isna(result.X.loc[result.X.index[0], "PT08.S1(CO)"])
    assert result.metadata.iloc[0].tolist() == [-200, -200]
    assert result.y.iloc[0] == 1.0


def test_missing_summary_separates_sentinel_nan_and_uses_input_rows() -> None:
    dataframe = _dataframe()
    dataframe.loc[0, "PT08.S1(CO)"] = -200
    dataframe.loc[1, "PT08.S1(CO)"] = float("nan")
    dataframe.loc[2, "CO(GT)"] = -200

    result = prepare_dataset(dataframe, "CO(GT)")
    row = result.missing_summary.loc["PT08.S1(CO)"]

    assert result.missing_summary.columns.tolist() == [
        "sentinel_count",
        "nan_count",
        "missing_count",
        "missing_percent",
    ]
    assert row.to_dict() == {
        "sentinel_count": 1.0,
        "nan_count": 1.0,
        "missing_count": 2.0,
        "missing_percent": 40.0,
    }
    assert result.missing_summary.loc["CO(GT)", "sentinel_count"] == 1
    assert result.missing_summary.loc["CO(GT)", "missing_percent"] == 20.0
    assert result.input_rows == 5


def test_target_sentinel_and_nan_rows_are_dropped_but_feature_nan_is_kept() -> None:
    dataframe = _dataframe()
    dataframe.loc[1, "CO(GT)"] = -200
    dataframe.loc[3, "CO(GT)"] = float("nan")
    dataframe.loc[2, "RH"] = float("nan")

    result = prepare_dataset(dataframe, "CO(GT)")

    assert result.dropped_target_rows == 2
    assert result.output_rows == 3
    assert pd.isna(result.X.loc[2, "RH"])
    assert result.missing_summary.loc["CO(GT)", "missing_count"] == 2
    assert result.missing_summary.loc["CO(GT)", "missing_percent"] == 40.0


def test_all_missing_target_is_rejected() -> None:
    dataframe = _dataframe()
    dataframe["CO(GT)"] = -200

    with pytest.raises(ValueError, match="geçerli değer yok"):
        prepare_dataset(dataframe, "CO(GT)")


@pytest.mark.parametrize("infinite", [float("inf"), float("-inf")])
def test_infinite_measurements_are_rejected(infinite: float) -> None:
    dataframe = _dataframe()
    dataframe.loc[0, "CO(GT)"] = infinite

    with pytest.raises(ValueError, match="sonsuz"):
        prepare_dataset(dataframe, "CO(GT)")


def test_metadata_and_all_outputs_keep_matching_original_indices() -> None:
    dataframe = _dataframe()
    dataframe.index = [7, 2, 7, 1, 2]
    dataframe.iloc[1, dataframe.columns.get_loc("CO(GT)")] = -200

    result = prepare_dataset(dataframe, "CO(GT)")

    assert result.X.index.tolist() == [7, 7, 1, 2]
    assert result.y.index.tolist() == result.X.index.tolist()
    assert result.metadata.index.tolist() == result.X.index.tolist()
    assert result.output_rows + result.dropped_target_rows == result.input_rows


def test_original_dataframe_is_unchanged() -> None:
    dataframe = _dataframe()
    dataframe.loc[0, "RH"] = -200
    dataframe.loc[2, "CO(GT)"] = float("nan")
    original = dataframe.copy(deep=True)

    prepare_dataset(dataframe, "CO(GT)")

    pd.testing.assert_frame_equal(dataframe, original)


def test_missing_summary_precedes_target_row_dropping() -> None:
    dataframe = _dataframe()
    dataframe.loc[[0, 1, 2], "CO(GT)"] = -200

    result = prepare_dataset(dataframe, "CO(GT)")

    assert result.input_rows == 5
    assert result.output_rows == 2
    assert result.dropped_target_rows == 3
    assert result.missing_summary.loc["CO(GT)", "missing_percent"] == 60.0


def test_measurement_schema_errors_are_rejected() -> None:
    dataframe = _dataframe().drop(columns=["AH"])
    with pytest.raises(ValueError, match="eksik"):
        prepare_dataset(dataframe, "CO(GT)")

    dataframe = _dataframe()
    dataframe["unexpected"] = 0
    with pytest.raises(ValueError, match="fazladan"):
        prepare_dataset(dataframe, "CO(GT)")

    dataframe = _dataframe()
    dataframe = dataframe[[*reversed(dataframe.columns)]]
    with pytest.raises(ValueError, match="sırası"):
        prepare_dataset(dataframe, "CO(GT)")

    dataframe = _dataframe()
    dataframe.columns = [*dataframe.columns[:-1], "T"]
    with pytest.raises(ValueError, match="Yinelenen"):
        prepare_dataset(dataframe, "CO(GT)")


def test_nonnumeric_measurement_empty_dataframe_and_wrong_input_are_rejected() -> None:
    dataframe = _dataframe()
    dataframe["CO(GT)"] = ["1", "2", "3", "4", "5"]
    with pytest.raises(ValueError, match="Sayısal"):
        prepare_dataset(dataframe, "CO(GT)")

    with pytest.raises(ValueError, match="boş"):
        prepare_dataset(_dataframe(rows=0), "CO(GT)")

    with pytest.raises(TypeError, match="DataFrame"):
        prepare_dataset([], "CO(GT)")  # type: ignore[arg-type]
