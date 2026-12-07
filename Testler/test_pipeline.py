"""Integration tests for the existing data and preprocessing modules."""

from datetime import datetime

import pandas as pd
import pytest

from Kaynak_Kodlar import pipeline
from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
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


def test_caller_can_choose_another_target_and_feature_order() -> None:
    result = _run(
        target_column="C6H6(GT)",
        feature_columns=["RH", "PT08.S2(NMHC)"],
    )

    assert result.prepared_dataset.target_column == "C6H6(GT)"
    assert result.prepared_dataset.X.columns.tolist() == [
        "RH",
        "PT08.S2(NMHC)",
    ]
    assert "C6H6(GT)" not in result.X_train.columns
    assert result.X_train.columns.tolist() == ["RH", "PT08.S2(NMHC)"]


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
