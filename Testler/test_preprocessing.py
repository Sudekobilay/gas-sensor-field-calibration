"""Synthetic tests for training-only preprocessing behavior."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler, StandardScaler

from Kaynak_Kodlar.preprocessing import preprocessing as preprocessing_module
from Kaynak_Kodlar.preprocessing.preprocessing import Preprocessor


def _training_frame() -> pd.DataFrame:
    """Return a small numeric frame with a missing training observation."""
    return pd.DataFrame(
        {
            "a": [1.0, np.nan, 5.0],
            "b": [10.0, 20.0, 30.0],
        },
        index=[8, 3, 8],
    )


def test_mean_imputation_and_standard_scaling_use_training_parameters() -> None:
    X_train = _training_frame()

    result = Preprocessor("mean", scaling="standard").fit_transform(X_train)

    assert result.columns.tolist() == ["a", "b"]
    np.testing.assert_allclose(result["a"], [-np.sqrt(1.5), 0.0, np.sqrt(1.5)])
    np.testing.assert_allclose(result["b"], [-np.sqrt(1.5), 0.0, np.sqrt(1.5)])


def test_median_imputation_and_robust_scaling_numeric_result() -> None:
    X_train = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0, 5.0],
            "b": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    preprocessor = Preprocessor("median", scaling="robust")

    result = preprocessor.fit_transform(X_train)

    assert isinstance(preprocessor.scaler_, RobustScaler)
    np.testing.assert_allclose(preprocessor.imputer_.statistics_, [3.0, 30.0])
    np.testing.assert_allclose(result["a"], [-1.0, -0.5, 0.0, 0.5, 1.0])
    np.testing.assert_allclose(result["b"], [-1.0, -0.5, 0.0, 0.5, 1.0])


def test_scaling_none_returns_float_imputed_values() -> None:
    result = Preprocessor("mean", scaling=None).fit_transform(_training_frame())

    np.testing.assert_allclose(
        result.to_numpy(), [[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]]
    )
    assert result.dtypes.tolist() == [np.dtype("float64"), np.dtype("float64")]


def test_fit_transform_and_separate_fit_transform_methods() -> None:
    X_train = _training_frame()
    preprocessor = Preprocessor("mean", scaling=None)

    assert preprocessor.fit(X_train) is preprocessor
    transformed = preprocessor.transform(X_train)
    expected = preprocessor.fit_transform(X_train)

    pd.testing.assert_frame_equal(transformed, expected)


def test_imputation_precedes_scaler_fitting() -> None:
    preprocessor = Preprocessor("mean", scaling="standard")

    preprocessor.fit(_training_frame())

    np.testing.assert_allclose(preprocessor.imputer_.statistics_, [3.0, 20.0])
    np.testing.assert_allclose(preprocessor.scaler_.mean_, [3.0, 20.0])


def test_transform_uses_training_imputation_and_scaling_statistics_only() -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(_training_frame())
    imputer_statistics = preprocessor.imputer_.statistics_.copy()
    scaler_mean = preprocessor.scaler_.mean_.copy()
    scaler_scale = preprocessor.scaler_.scale_.copy()
    validation = pd.DataFrame({"a": [1000.0, np.nan], "b": [900.0, 800.0]})

    result = preprocessor.transform(validation)

    np.testing.assert_allclose(preprocessor.imputer_.statistics_, imputer_statistics)
    np.testing.assert_allclose(preprocessor.scaler_.mean_, scaler_mean)
    np.testing.assert_allclose(preprocessor.scaler_.scale_, scaler_scale)
    expected_first = [
        (1000.0 - 3.0) / np.sqrt(8.0 / 3.0),
        (900.0 - 20.0) / np.sqrt(200.0 / 3.0),
    ]
    expected_second = [0.0, (800.0 - 20.0) / np.sqrt(200.0 / 3.0)]
    np.testing.assert_allclose(result.iloc[0], expected_first)
    np.testing.assert_allclose(result.iloc[1], expected_second)


@pytest.mark.parametrize("scaling", [None, "standard", "robust"])
def test_entirely_missing_validation_column_uses_training_imputation_value(
    scaling: str | None,
) -> None:
    preprocessor = Preprocessor("mean", scaling=scaling).fit(_training_frame())
    validation = pd.DataFrame({"a": [np.nan, np.nan], "b": [7.0, 8.0]})

    result = preprocessor.transform(validation)

    expected_a = [3.0, 3.0] if scaling is None else [0.0, 0.0]
    np.testing.assert_allclose(result["a"], expected_a)
    assert np.isfinite(result.to_numpy()).all()


def test_transform_does_not_refit_and_repeated_transform_is_reproducible() -> None:
    preprocessor = Preprocessor("median", scaling="robust").fit(_training_frame())
    state = preprocessor._state
    X = pd.DataFrame({"a": [100.0, np.nan], "b": [500.0, 700.0]})

    first = preprocessor.transform(X)
    second = preprocessor.transform(X)

    assert preprocessor._state is state
    pd.testing.assert_frame_equal(first, second)


def test_refit_successfully_replaces_old_parameters() -> None:
    preprocessor = Preprocessor("mean", scaling=None).fit(_training_frame())
    X_new = pd.DataFrame({"x": [10.0, np.nan], "y": [100.0, 300.0]})

    preprocessor.fit(X_new)

    assert preprocessor.feature_names_in_.tolist() == ["x", "y"]
    np.testing.assert_allclose(preprocessor.imputer_.statistics_, [10.0, 200.0])
    pd.testing.assert_frame_equal(
        preprocessor.transform(X_new),
        pd.DataFrame({"x": [10.0, 10.0], "y": [100.0, 300.0]}),
    )


def test_failed_refit_preserves_previous_fitted_state() -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(_training_frame())
    state = preprocessor._state
    expected = preprocessor.transform(_training_frame())
    invalid_training = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})

    with pytest.raises(ValueError, match="entirely missing"):
        preprocessor.fit(invalid_training)

    assert preprocessor._state is state
    pd.testing.assert_frame_equal(preprocessor.transform(_training_frame()), expected)


def test_failed_scaler_refit_keeps_previous_state_active(monkeypatch) -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(_training_frame())
    state = preprocessor._state
    expected = preprocessor.transform(_training_frame())

    class FailingScaler:
        def fit(self, values: np.ndarray) -> None:
            raise RuntimeError("simulated scaler fit failure")

    monkeypatch.setattr(preprocessing_module, "StandardScaler", FailingScaler)
    new_training = pd.DataFrame({"x": [1.0, 3.0], "y": [10.0, 30.0]})

    with pytest.raises(RuntimeError, match="simulated scaler fit failure"):
        preprocessor.fit(new_training)

    assert preprocessor._state is state
    pd.testing.assert_frame_equal(preprocessor.transform(_training_frame()), expected)


def test_failed_numerical_scaler_refit_preserves_previous_state() -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(_training_frame())
    state = preprocessor._state
    expected = preprocessor.transform(_training_frame())
    extreme_training = pd.DataFrame({"x": [1.0e200, 1.1e200, 1.2e200]})

    with pytest.raises(ValueError, match="Scaling fit stage"):
        preprocessor.fit(extreme_training)

    assert preprocessor._state is state
    pd.testing.assert_frame_equal(preprocessor.transform(_training_frame()), expected)


class _NonFiniteTransformScaler:
    """Test double with finite fitted parameters and a non-finite transform."""

    def __init__(self, output_value: float) -> None:
        self.output_value = output_value

    def fit(self, values: np.ndarray) -> "_NonFiniteTransformScaler":
        self.mean_ = np.zeros(values.shape[1])
        self.var_ = np.ones(values.shape[1])
        self.scale_ = np.ones(values.shape[1])
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.full_like(values, self.output_value)


@pytest.mark.parametrize("output_value", [np.inf, np.nan])
def test_fit_rejects_non_finite_training_scaler_transform(
    monkeypatch, output_value: float
) -> None:
    monkeypatch.setattr(
        preprocessing_module,
        "StandardScaler",
        lambda: _NonFiniteTransformScaler(output_value),
    )
    preprocessor = Preprocessor("mean", scaling="standard")

    with pytest.raises(ValueError, match="Training scaling transform stage"):
        preprocessor.fit(_training_frame())

    assert preprocessor._state is None


@pytest.mark.parametrize("output_value", [np.inf, np.nan])
def test_failed_training_scaler_transform_refit_preserves_previous_state(
    monkeypatch, output_value: float
) -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(_training_frame())
    state = preprocessor._state
    expected = preprocessor.transform(_training_frame())
    monkeypatch.setattr(
        preprocessing_module,
        "StandardScaler",
        lambda: _NonFiniteTransformScaler(output_value),
    )

    with pytest.raises(ValueError, match="Training scaling transform stage"):
        preprocessor.fit(
            pd.DataFrame({"new_a": [1.0, 2.0], "new_b": [10.0, 20.0]})
        )

    assert preprocessor._state is state
    pd.testing.assert_frame_equal(preprocessor.transform(_training_frame()), expected)


def test_transform_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="fitted first"):
        Preprocessor("mean").transform(_training_frame())


@pytest.mark.parametrize("shape", [(0, 2), (2, 0)])
def test_empty_dataframes_are_rejected(shape: tuple[int, int]) -> None:
    empty = pd.DataFrame(index=range(shape[0]), columns=range(shape[1]))

    with pytest.raises(ValueError, match="at least one row and one column"):
        Preprocessor("mean").fit(empty)


@pytest.mark.parametrize("value", [[], np.array([[1.0]])])
def test_non_dataframe_fit_input_is_rejected(value: object) -> None:
    with pytest.raises(TypeError, match="pandas DataFrame"):
        Preprocessor("mean").fit(value)  # type: ignore[arg-type]


def test_non_dataframe_transform_input_is_rejected() -> None:
    preprocessor = Preprocessor("mean").fit(_training_frame())

    with pytest.raises(TypeError, match="pandas DataFrame"):
        preprocessor.transform([[1.0, 2.0]])  # type: ignore[arg-type]


def test_entirely_missing_training_column_is_rejected() -> None:
    X_train = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})

    with pytest.raises(ValueError, match="entirely missing.*b"):
        Preprocessor("mean").fit(X_train)


def test_non_numeric_feature_is_rejected() -> None:
    X_train = pd.DataFrame({"numeric": [1.0, 2.0], "text": ["1", "2"]})

    with pytest.raises(TypeError, match="real numeric"):
        Preprocessor("mean").fit(X_train)


def test_boolean_feature_is_rejected() -> None:
    X_train = pd.DataFrame({"numeric": [1.0, 2.0], "flag": [True, False]})

    with pytest.raises(TypeError, match="Boolean"):
        Preprocessor("mean").fit(X_train)


@pytest.mark.parametrize("infinite", [np.inf, -np.inf])
def test_infinite_values_are_rejected(infinite: float) -> None:
    X_train = pd.DataFrame({"a": [1.0, infinite]})

    with pytest.raises(ValueError, match="Input validation stage.*infinite"):
        Preprocessor("mean").fit(X_train)


def test_extreme_finite_input_is_accepted_when_operations_remain_finite() -> None:
    X_train = pd.DataFrame({"large": [1.0e200, np.nan, 1.2e200]})

    result = Preprocessor("mean", scaling=None).fit_transform(X_train)

    np.testing.assert_allclose(result["large"], [1.0e200, 1.1e200, 1.2e200])
    assert np.isfinite(result.to_numpy()).all()


@pytest.mark.parametrize("strategy", ["mean", "median"])
def test_imputation_overflow_is_reported_at_imputation_stage(
    strategy: str,
) -> None:
    X_train = pd.DataFrame({"large": [1.7e308, 1.7e308, np.nan]})

    with pytest.raises(ValueError, match="Imputation stage"):
        Preprocessor(strategy, scaling=None).fit(X_train)


def test_scaler_fit_overflow_is_reported_at_scaling_stage() -> None:
    X_train = pd.DataFrame({"large": [1.0e200, 1.1e200, 1.2e200]})

    with pytest.raises(ValueError, match="Scaling fit stage"):
        Preprocessor("mean", scaling="standard").fit(X_train)


def test_transform_scaling_overflow_is_reported_at_scaling_stage() -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(
        pd.DataFrame({"a": [0.0, 0.5, 1.0]})
    )

    with pytest.raises(ValueError, match="Scaling stage"):
        preprocessor.transform(pd.DataFrame({"a": [1.0e308]}))


def test_duplicate_column_names_are_rejected() -> None:
    X_train = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])

    with pytest.raises(ValueError, match="duplicate column"):
        Preprocessor("mean").fit(X_train)


@pytest.mark.parametrize(
    "columns",
    [
        ["a"],
        ["a", "b", "extra"],
        ["b", "a"],
    ],
)
def test_transform_rejects_missing_extra_or_reordered_columns(
    columns: list[str],
) -> None:
    preprocessor = Preprocessor("mean").fit(_training_frame())
    values = {"a": [1.0], "b": [2.0], "extra": [3.0]}
    X = pd.DataFrame({column: values[column] for column in columns})

    with pytest.raises(ValueError, match="schema does not match fit"):
        preprocessor.transform(X)


@pytest.mark.parametrize("names", [["", "b"], ["   ", "b"], [1, "b"]])
def test_invalid_column_names_are_rejected(names: list[object]) -> None:
    X_train = pd.DataFrame([[1.0, 2.0]], columns=names)

    with pytest.raises(ValueError, match="column names"):
        Preprocessor("mean").fit(X_train)


@pytest.mark.parametrize("strategy", [None, 1, True])
def test_invalid_imputation_strategy_types_are_rejected(strategy: object) -> None:
    with pytest.raises(TypeError, match="imputation_strategy"):
        Preprocessor(strategy)  # type: ignore[arg-type]


@pytest.mark.parametrize("strategy", ["most_frequent", "", "Mean"])
def test_invalid_imputation_strategy_values_are_rejected(strategy: str) -> None:
    with pytest.raises(ValueError, match="mean.*median"):
        Preprocessor(strategy)


@pytest.mark.parametrize("scaling", [1, True, []])
def test_invalid_scaling_types_are_rejected(scaling: object) -> None:
    with pytest.raises(TypeError, match="scaling"):
        Preprocessor("mean", scaling=scaling)  # type: ignore[arg-type]


@pytest.mark.parametrize("scaling", ["minmax", "", "Standard"])
def test_invalid_scaling_values_are_rejected(scaling: str) -> None:
    with pytest.raises(ValueError, match="standard.*robust"):
        Preprocessor("mean", scaling=scaling)


def test_imputation_strategy_is_required() -> None:
    with pytest.raises(TypeError):
        Preprocessor()  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("setting", "replacement"),
    [("imputation_strategy", "median"), ("scaling", "robust")],
)
def test_configuration_is_read_only_before_fit(
    setting: str, replacement: str
) -> None:
    preprocessor = Preprocessor("mean", scaling="standard")

    with pytest.raises(AttributeError):
        setattr(preprocessor, setting, replacement)

    assert preprocessor.imputation_strategy == "mean"
    assert preprocessor.scaling == "standard"


@pytest.mark.parametrize(
    ("setting", "replacement"),
    [("imputation_strategy", "median"), ("scaling", "robust")],
)
def test_configuration_is_read_only_after_fit(
    setting: str, replacement: str
) -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(_training_frame())

    with pytest.raises(AttributeError):
        setattr(preprocessor, setting, replacement)

    assert preprocessor.imputation_strategy == preprocessor.imputer_.strategy
    assert preprocessor.scaling == "standard"
    assert isinstance(preprocessor.scaler_, StandardScaler)


def test_failed_configuration_changes_do_not_change_transform_result() -> None:
    preprocessor = Preprocessor("mean", scaling="standard").fit(_training_frame())
    expected = preprocessor.transform(_training_frame())

    with pytest.raises(AttributeError):
        preprocessor.imputation_strategy = "median"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        preprocessor.scaling = "robust"  # type: ignore[misc]

    assert preprocessor.imputation_strategy == "mean"
    assert preprocessor.scaling == "standard"
    pd.testing.assert_frame_equal(preprocessor.transform(_training_frame()), expected)


def test_indices_columns_and_input_values_are_preserved() -> None:
    X_train = _training_frame()
    original = X_train.copy(deep=True)

    result = Preprocessor("mean", scaling=None).fit_transform(X_train)

    pd.testing.assert_frame_equal(X_train, original)
    assert result.index.equals(X_train.index)
    assert result.index.tolist() == [8, 3, 8]
    assert result.columns.equals(X_train.columns)


def test_nullable_numeric_values_are_accepted_and_output_is_finite_float() -> None:
    X_train = pd.DataFrame(
        {
            "integer": pd.Series([1, pd.NA, 3], dtype="Int64"),
            "decimal": pd.Series([1.5, 2.5, 3.5], dtype="Float64"),
        }
    )

    result = Preprocessor("median", scaling=None).fit_transform(X_train)

    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)
    assert np.isfinite(result.to_numpy()).all()
    assert not result.isna().any().any()
