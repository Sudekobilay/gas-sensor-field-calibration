"""Shared validation and prediction contract for single-output regressors."""

import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd


class BaseRegressor(ABC):
    """Base class for regressors that consume aligned pandas features/targets.

    Subclasses implement only their model-specific fitting and prediction.
    This class validates inputs and preserves the fitted feature schema; it
    does not split data, preprocess features or calculate evaluation metrics.
    """

    def __init__(self) -> None:
        self._fitted_state: Any = None
        self._feature_names: pd.Index | None = None

    @staticmethod
    def _numeric_array(values: pd.Series | pd.DataFrame, name: str) -> np.ndarray:
        """Convert real numeric pandas data to finite float64 without mutation."""
        if isinstance(values, pd.Series):
            typed_columns = [(values.name, values.dtype)]
        else:
            typed_columns = [
                (column, values[column].dtype) for column in values.columns
            ]
        boolean_columns = [
            column
            for column, dtype in typed_columns
            if pd.api.types.is_bool_dtype(dtype)
        ]
        if boolean_columns:
            raise TypeError(
                f"{name} must not contain boolean values: {boolean_columns}"
            )
        non_numeric_columns = [
            column
            for column, dtype in typed_columns
            if not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ]
        if non_numeric_columns:
            raise TypeError(
                f"{name} must contain real numeric data: {non_numeric_columns}"
            )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with np.errstate(over="raise", invalid="raise"):
                    array = values.to_numpy(dtype=np.float64, copy=True)
        except (
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
            RuntimeWarning,
        ) as error:
            raise ValueError(f"{name} cannot be represented as float64") from error
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must not contain NaN or infinite values")
        return array

    @classmethod
    def _validate_features(cls, X: object) -> tuple[pd.DataFrame, np.ndarray]:
        """Validate non-empty feature DataFrame and return copied float values."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if X.empty or X.shape[1] == 0:
            raise ValueError("X must contain at least one row and one feature")
        if X.columns.has_duplicates:
            duplicates = X.columns[X.columns.duplicated()].tolist()
            raise ValueError(f"X contains duplicate column names: {duplicates}")
        invalid_types = [name for name in X.columns if not isinstance(name, str)]
        if invalid_types:
            raise TypeError(f"X column names must be strings: {invalid_types}")
        invalid_names = [name for name in X.columns if not name.strip()]
        if invalid_names:
            raise ValueError(f"X column names must be non-empty: {invalid_names}")
        return X, cls._numeric_array(X, "X")

    @classmethod
    def _validate_target(cls, y: object) -> tuple[pd.Series, np.ndarray]:
        """Validate a non-empty, finite, single-target pandas Series."""
        if not isinstance(y, pd.Series):
            raise TypeError("y must be a pandas Series for single-target regression")
        if y.empty:
            raise ValueError("y must contain at least one target value")
        return y, cls._numeric_array(y, "y")

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        X_validation: pd.DataFrame | None = None,
        y_validation: pd.Series | None = None,
    ) -> "BaseRegressor":
        """Fit on aligned training data and optionally pass a validation pair.

        Validation rows must align with each other and use the fitted feature
        schema, but their index labels need not match training labels. A model
        commits its candidate fitted state only after fitting succeeds.
        """
        X_frame, X_values = self._validate_features(X)
        y_series, y_values = self._validate_target(y)
        if len(X_frame) != len(y_series):
            raise ValueError("X and y must contain the same number of rows")
        if not X_frame.index.equals(y_series.index):
            raise ValueError("X and y indices must match in the same order")

        if (X_validation is None) != (y_validation is None):
            raise ValueError(
                "X_validation and y_validation must be provided together"
            )

        validation_X_values: np.ndarray | None = None
        validation_y_values: np.ndarray | None = None
        if X_validation is not None and y_validation is not None:
            validation_X_frame, validation_X_values = self._validate_features(
                X_validation
            )
            validation_y_series, validation_y_values = self._validate_target(
                y_validation
            )
            if len(validation_X_frame) != len(validation_y_series):
                raise ValueError(
                    "X_validation and y_validation must contain the same number "
                    "of rows"
                )
            if not validation_X_frame.index.equals(validation_y_series.index):
                raise ValueError(
                    "X_validation and y_validation indices must match in the "
                    "same order"
                )
            if not validation_X_frame.columns.equals(X_frame.columns):
                raise ValueError(
                    "X_validation feature names and order must match training X"
                )

        new_state = self._fit_validated(
            X_values,
            y_values,
            validation_X_values,
            validation_y_values,
        )
        self._fitted_state = new_state
        self._feature_names = X_frame.columns.copy()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return finite predictions in input row order with shape ``(n,)``."""
        if self._fitted_state is None or self._feature_names is None:
            raise RuntimeError("Regressor must be successfully fitted before predict")
        X_frame, X_values = self._validate_features(X)
        expected = tuple(self._feature_names.tolist())
        actual = tuple(X_frame.columns.tolist())
        if actual != expected:
            missing = [name for name in expected if name not in actual]
            extra = [name for name in actual if name not in expected]
            details = []
            if missing:
                details.append(f"missing columns: {missing}")
            if extra:
                details.append(f"unexpected columns: {extra}")
            if not missing and not extra:
                details.append("column order differs from fit")
            raise ValueError(
                "X schema does not match fitted features: " + "; ".join(details)
            )

        predictions = np.asarray(
            self._predict_validated(X_values, self._fitted_state),
            dtype=np.float64,
        )
        if predictions.shape != (len(X_frame),):
            raise ValueError(
                "Regressor prediction must have shape "
                f"({len(X_frame)},), got {predictions.shape}"
            )
        if not np.isfinite(predictions).all():
            raise ValueError("Regressor produced NaN or infinite predictions")
        return predictions

    @property
    def feature_names_in_(self) -> np.ndarray:
        """Return a copy of fitted feature names in their original order."""
        self._require_fitted()
        assert self._feature_names is not None
        return self._feature_names.to_numpy(dtype=object, copy=True)

    @property
    def n_features_in_(self) -> int:
        """Return the fitted feature count."""
        return len(self.feature_names_in_)

    def _require_fitted(self) -> Any:
        if self._fitted_state is None:
            raise RuntimeError("Regressor must be successfully fitted first")
        return self._fitted_state

    @abstractmethod
    def _fit_validated(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_validation: np.ndarray | None,
        y_validation: np.ndarray | None,
    ) -> Any:
        """Train from validated float64 arrays and optional validation arrays."""

    @abstractmethod
    def _predict_validated(self, X: np.ndarray, state: Any) -> np.ndarray:
        """Predict with a fitted state from validated feature values."""
