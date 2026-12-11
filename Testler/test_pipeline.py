"""Integration tests for the existing data and preprocessing modules."""

from datetime import datetime

import pandas as pd
import pytest

from Kaynak_Kodlar import pipeline
from Kaynak_Kodlar.data.d2_protocol import (
    D2_EMBARGO_HOURS,
    D2_FEATURE_COLUMNS,
    D2_IMPUTATION_STRATEGY,
    D2_SCALING,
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
from Kaynak_Kodlar.preprocessing.preprocessing import Preprocessor


def _dataframe() -> pd.DataFrame:
    """Return a small full-schema source frame with duplicate, unordered labels."""
    rows = 6
    values: dict[str, object] = {
        "Date": ["01/01/2020"] * rows,
        "Time": [f"{hour:02d}:00:00" for hour in range(rows)],
    }
    values.update(
        {
            column: [float(row + 1) for row in range(rows)]
            for column in EXPECTED_COLUMNS[2:]
        }
    )
    values["PT08.S1(CO)"] = [1.0, float("nan"), 3.0, float("nan"), float("nan"), 7.0]
    frame = pd.DataFrame(values, columns=EXPECTED_COLUMNS)
    frame.index = [8, 8, 3, 10, 3, 1]
    return frame


@pytest.fixture(autouse=True)
def _use_synthetic_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: _dataframe())


def _run(**overrides: object) -> pipeline.PipelineResult:
    arguments: dict[str, object] = {
        "target_column": "CO(GT)",
        "train_end": datetime(2020, 1, 1, 3),
        "validation_end": datetime(2020, 1, 1, 5),
        "imputation_strategy": "mean",
        "feature_columns": ["PT08.S1(CO)", "T"],
        "scaling": None,
    }
    arguments.update(overrides)
    return pipeline.run_pipeline(**arguments)  # type: ignore[arg-type]


def test_end_to_end_fit_is_train_only_and_validation_test_only_transform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _dataframe()
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: source)
    real_preprocessor = Preprocessor
    created: list[object] = []

    class RecordingPreprocessor:
        def __init__(self, **kwargs: object) -> None:
            self.delegate = real_preprocessor(**kwargs)  # type: ignore[arg-type]
            self.fit_inputs: list[pd.DataFrame] = []
            self.transform_inputs: list[pd.DataFrame] = []
            created.append(self)

        def fit(self, X_train: pd.DataFrame) -> "RecordingPreprocessor":
            self.fit_inputs.append(X_train)
            self.delegate.fit(X_train)
            return self

        def transform(self, X: pd.DataFrame) -> pd.DataFrame:
            self.transform_inputs.append(X)
            return self.delegate.transform(X)

    monkeypatch.setattr(pipeline, "Preprocessor", RecordingPreprocessor)
    result = _run()
    recorder = created[0]

    assert result.validation_report.is_valid
    assert recorder.fit_inputs == [result.split.train.X]
    assert len(recorder.transform_inputs) == 3
    assert recorder.transform_inputs[0] is result.split.train.X
    assert recorder.transform_inputs[1] is result.split.validation.X
    assert recorder.transform_inputs[2] is result.split.test.X
    assert result.preprocessor is recorder


def test_validation_failure_stops_before_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _dataframe().drop(columns=["Date"])
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: source)

    def unexpected_prepare(*args: object, **kwargs: object) -> None:
        raise AssertionError("Preparation must not run after validation failure")

    monkeypatch.setattr(pipeline, "prepare_dataset", unexpected_prepare)
    with pytest.raises(ValueError, match="Dataset validation failed"):
        _run()


def test_result_keeps_positional_xy_metadata_alignment() -> None:
    result = _run()

    for name in ("train", "validation", "test"):
        partition = getattr(result.split, name)
        X = getattr(result, f"X_{name}")
        y = getattr(result, f"y_{name}")
        metadata = getattr(result, f"metadata_{name}")
        assert len(X) == len(y) == len(metadata)
        assert X.index.equals(y.index)
        assert X.index.equals(metadata.index)
        assert X.index.tolist() == partition.X.index.tolist()
    assert result.split.total_rows == result.prepared_dataset.output_rows
    assert result.X_train.columns.tolist() == ["PT08.S1(CO)", "T"]


def test_validation_features_use_training_imputation_value() -> None:
    result = _run()

    # Training PT08.S1 values are 1 and 3 with one missing value, so mean=2.
    assert result.X_validation["PT08.S1(CO)"].tolist() == [2.0, 2.0]
    assert result.X_test["PT08.S1(CO)"].tolist() == [7.0]
    assert result.X_validation.isna().sum().sum() == 0
    assert result.X_test.isna().sum().sum() == 0


def test_pipeline_carries_source_path_and_sha256(tmp_path) -> None:
    source = tmp_path / "selected-source.xlsx"
    source.write_bytes(b"user supplied source file")

    result = _run(path=source)
    expected = dataset_source_metadata(source)

    assert result.source_relative_path == expected["repository_relative_path"]
    assert result.source_sha256 == expected["sha256"]


def test_caller_can_choose_another_target_and_feature_order() -> None:
    result = _run(
        target_column="C6H6(GT)",
        feature_columns=["RH", "PT08.S2(NMHC)"],
        allow_c6h6_s2_sensitivity=True,
    )

    assert result.prepared_dataset.target_column == "C6H6(GT)"
    assert result.prepared_dataset.X.columns.tolist() == [
        "RH",
        "PT08.S2(NMHC)",
    ]
    assert "C6H6(GT)" not in result.X_train.columns
    assert result.X_train.columns.tolist() == ["RH", "PT08.S2(NMHC)"]
    assert result.prepared_dataset.experiment_type == "c6h6_s2_sensitivity"


def test_pipeline_uses_safe_default_features_without_reference_gases() -> None:
    result = _run(target_column="C6H6(GT)", feature_columns=None)

    assert "PT08.S2(NMHC)" not in result.X_train
    assert not set(["CO(GT)", "NMHC(GT)", "NOx(GT)", "NO2(GT)"]) & set(
        result.X_train.columns
    )
    assert result.prepared_dataset.experiment_type == "primary"


def test_uci_protocol_applies_48_hour_embargo_and_expected_target_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pipeline,
        "load_dataset",
        lambda **kwargs: load_dataset(**kwargs),
    )
    result = pipeline.run_d2_pipeline()

    assert [
        len(result.y_train),
        len(result.y_validation),
        len(result.y_test),
    ] == [5450, 1384, 2064]
    assert result.split.total_rows == 8898
    assert result.split.excluded_rows == 93
    assert result.split.embargo_hours == 48

    def timestamps(metadata: pd.DataFrame) -> pd.Series:
        dates = pd.to_datetime(metadata["Date"]).dt.strftime("%Y-%m-%d")
        return pd.to_datetime(dates + " " + metadata["Time"].astype(str))

    train_times = timestamps(result.metadata_train)
    validation_times = timestamps(result.metadata_validation)
    test_times = timestamps(result.metadata_test)
    assert train_times.iloc[0] == pd.Timestamp(D2_TRAIN_START)
    assert train_times.iloc[-1] == pd.Timestamp("2004-10-29 23:00:00")
    assert validation_times.iloc[0] == pd.Timestamp("2004-11-01 00:00:00")
    assert validation_times.iloc[-1] == pd.Timestamp("2004-12-31 23:00:00")
    # Jan 3 is the test-window boundary; earlier rows have missing targets and
    # are removed during preparation, so the first scored target is later.
    assert test_times.iloc[0] == pd.Timestamp("2005-01-05 01:00:00")
    assert test_times.iloc[0] >= pd.Timestamp("2005-01-03 00:00:00")
    assert test_times.iloc[-1] == pd.Timestamp("2005-04-04 14:00:00")
    assert test_times.iloc[-1] < pd.Timestamp(D2_TEST_END)
    assert not train_times.between(
        pd.Timestamp("2004-10-30"), pd.Timestamp("2004-11-01"), inclusive="left"
    ).any()
    assert not validation_times.between(
        pd.Timestamp("2005-01-01"), pd.Timestamp("2005-01-03"), inclusive="left"
    ).any()
    assert result.preprocessor.feature_names_in_.tolist() == [
        "PT08.S1(CO)",
        "PT08.S3(NOx)",
        "PT08.S4(NO2)",
        "PT08.S5(O3)",
        "T",
        "RH",
    ]


def test_d2_pointwise_wrapper_uses_canonical_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def capture(**kwargs: object) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(pipeline, "run_pipeline", capture)
    pipeline.run_d2_pipeline()

    assert captured == {
        "target_column": "C6H6(GT)",
        "train_end": D2_TRAIN_END,
        "validation_end": D2_VALIDATION_END,
        "imputation_strategy": D2_IMPUTATION_STRATEGY,
        "feature_columns": D2_FEATURE_COLUMNS,
        "embargo_hours": D2_EMBARGO_HOURS,
        "scaling": D2_SCALING,
        "start_timestamp": D2_TRAIN_START,
        "end_timestamp_exclusive": D2_TEST_END,
        "path": None,
        "sheet_name": "AirQualityUCI",
        "expected_frequency": "1h",
    }


def test_pipeline_rejects_s2_without_sensitivity_opt_in() -> None:
    with pytest.raises(ValueError, match="controlled sensitivity"):
        _run(target_column="C6H6(GT)", feature_columns=["PT08.S2(NMHC)"])


def test_pipeline_sensitivity_opt_in_requires_s2_feature() -> None:
    with pytest.raises(ValueError, match="requires target C6H6"):
        _run(
            target_column="C6H6(GT)",
            feature_columns=["PT08.S1(CO)"],
            allow_c6h6_s2_sensitivity=True,
        )


def test_pipeline_rejects_sensitivity_opt_in_for_other_target() -> None:
    with pytest.raises(ValueError, match="requires target C6H6"):
        _run(
            target_column="CO(GT)",
            feature_columns=["PT08.S1(CO)"],
            allow_c6h6_s2_sensitivity=True,
        )


@pytest.mark.parametrize(
    "reference", ["CO(GT)", "NMHC(GT)", "NOx(GT)", "NO2(GT)"]
)
def test_pipeline_rejects_reference_gas_features(reference: str) -> None:
    with pytest.raises(ValueError, match="Reference gas measurements"):
        _run(target_column="C6H6(GT)", feature_columns=["PT08.S1(CO)", reference])


def test_pipeline_does_not_modify_loader_dataframe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _dataframe()
    before = source.copy(deep=True)
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: source)

    _run()

    pd.testing.assert_frame_equal(source, before)


def test_invalid_boundary_type_uses_splitting_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: _dataframe())

    with pytest.raises(TypeError, match="pandas.Timestamp"):
        _run(train_end="2020-01-01 03:00:00")


def test_empty_partition_uses_splitting_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: _dataframe())

    with pytest.raises(ValueError, match="boş bölüm"):
        _run(
            train_end=datetime(2019, 12, 31),
            validation_end=datetime(2020, 1, 1, 5),
        )
