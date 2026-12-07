"""Training-only imputation and scaling for numeric feature DataFrames."""

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

_FittedState = tuple[
    str,
    str | None,
    SimpleImputer,
    StandardScaler | RobustScaler | None,
    pd.Index,
]


def _run_numeric_operation(stage: str, operation: Any) -> Any:
    """Run a numerical operation while converting overflow warnings to errors."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return operation()
    except (FloatingPointError, OverflowError, RuntimeWarning) as error:
        raise ValueError(
            f"{stage} stage encountered numerical overflow or a RuntimeWarning"
        ) from error


def _ensure_finite(values: np.ndarray, stage: str) -> None:
    """Reject NaN or infinity generated after an operation stage."""
    if not np.isfinite(values).all():
        raise ValueError(f"{stage} stage produced NaN or infinite values")


def _run_numeric_stage(stage: str, operation: Any) -> np.ndarray:
    """Run an operation and validate that its float output is finite."""
    result = _run_numeric_operation(
        stage,
        lambda: np.asarray(operation(), dtype=np.float64),
    )
    _ensure_finite(result, stage)
    return result


def _validate_dataframe(dataframe: object) -> np.ndarray:
    """Validate a feature frame and return an independent float representation."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    if dataframe.empty:
        raise ValueError("X must contain at least one row and one column")
    if dataframe.columns.has_duplicates:
        duplicates = dataframe.columns[dataframe.columns.duplicated()].tolist()
        raise ValueError(f"X contains duplicate column names: {duplicates}")

    invalid_names = [
        column
        for column in dataframe.columns
        if not isinstance(column, str) or not column.strip()
    ]
    if invalid_names:
        raise ValueError(
            "X column names must be non-empty strings; "
            f"invalid names: {invalid_names}"
        )

    boolean_columns = [
        column
        for column in dataframe.columns
        if pd.api.types.is_bool_dtype(dataframe[column].dtype)
    ]
    if boolean_columns:
        raise TypeError(f"Boolean feature columns are not supported: {boolean_columns}")

    non_numeric_columns = [
        column
        for column in dataframe.columns
        if not pd.api.types.is_numeric_dtype(dataframe[column].dtype)
        or pd.api.types.is_complex_dtype(dataframe[column].dtype)
    ]
    if non_numeric_columns:
        raise TypeError(
            "Feature columns must contain real numeric values; "
            f"invalid columns: {non_numeric_columns}"
        )

    try:
        values = _run_numeric_operation(
            "Input validation",
            lambda: dataframe.to_numpy(
                dtype=np.float64,
                na_value=np.nan,
                copy=True,
            ),
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "Input validation stage could not represent X as real float values"
        ) from error

    infinite_columns = [
        column
        for position, column in enumerate(dataframe.columns)
        if np.isinf(values[:, position]).any()
    ]
    if infinite_columns:
        raise ValueError(
            "Input validation stage found infinite values: "
            f"{infinite_columns}"
        )
    return values


class Preprocessor:
    """Fit imputation and optional scaling parameters on training data only.

    Args:
        imputation_strategy: Required imputation choice, either ``"mean"`` or
            ``"median"``. It is intentionally not inferred or defaulted.
        scaling: Optional scaling choice: ``"standard"``, ``"robust"``, or
            ``None``. ``None`` leaves imputed values unscaled.

    The class processes feature DataFrames only. It does not accept targets or
    metadata, create missingness indicators, select features, or split data.
    """

    def __init__(self, imputation_strategy: str, scaling: str | None = None) -> None:
        self._configuration = (imputation_strategy, scaling)
        self._state: _FittedState | None = None
        self._validate_configuration(imputation_strategy, scaling)

    @property
    def imputation_strategy(self) -> str:
        """Return the configured imputation strategy as a read-only setting."""
        if self._state is not None:
            return self._state[0]
        return self._configuration[0]

    @property
    def scaling(self) -> str | None:
        """Return the configured scaling choice as a read-only setting."""
        if self._state is not None:
            return self._state[1]
        return self._configuration[1]

    def _validate_configuration(
        self, imputation_strategy: object, scaling: object
    ) -> None:
        """Reject unsupported methods and parameter types without coercion."""
        if not isinstance(imputation_strategy, str):
            raise TypeError("imputation_strategy must be a string")
        if imputation_strategy not in {"mean", "median"}:
            raise ValueError(
                "imputation_strategy must be either 'mean' or 'median'"
            )
        if scaling is not None and not isinstance(scaling, str):
            raise TypeError("scaling must be 'standard', 'robust', or None")
        if scaling not in {None, "standard", "robust"}:
            raise ValueError("scaling must be 'standard', 'robust', or None")

    def _require_state(self) -> _FittedState:
        """Return fitted components or report that fit has not succeeded."""
        if self._state is None:
            raise RuntimeError("Preprocessor must be successfully fitted first")
        return self._state

    @property
    def imputer_(self) -> SimpleImputer:
        """Return the fitted training-only imputer for inspection."""
        return self._require_state()[2]

    @property
    def scaler_(self) -> StandardScaler | RobustScaler | None:
        """Return the fitted scaler, or ``None`` when scaling is disabled."""
        return self._require_state()[3]

    @property
    def feature_names_in_(self) -> np.ndarray:
        """Return a copy of the fitted feature names in their original order."""
        return np.asarray(self._require_state()[4].tolist(), dtype=object).copy()

    def fit(self, X_train: pd.DataFrame) -> "Preprocessor":
        """Learn imputation and scaling parameters from ``X_train`` only.

        A new set of components is prepared locally and becomes active only
        after all fitting steps succeed. A failed refit therefore preserves a
        previously successful state.
        """
        imputation_strategy, scaling = self._configuration
        self._validate_configuration(imputation_strategy, scaling)
        values = _validate_dataframe(X_train)
        empty_columns = [
            column
            for position, column in enumerate(X_train.columns)
            if np.isnan(values[:, position]).all()
        ]
        if empty_columns:
            raise ValueError(
                "Training columns cannot be entirely missing: "
                f"{empty_columns}"
            )

        new_imputer = SimpleImputer(
            strategy=imputation_strategy,
            keep_empty_features=True,
        )
        imputed_train = _run_numeric_stage(
            "Imputation",
            lambda: new_imputer.fit_transform(values),
        )
        _ensure_finite(new_imputer.statistics_, "Imputation")

        new_scaler: StandardScaler | RobustScaler | None
        if scaling == "standard":
            new_scaler = StandardScaler()
        elif scaling == "robust":
            new_scaler = RobustScaler()
        else:
            new_scaler = None

        if new_scaler is not None:
            _run_numeric_operation(
                "Scaling fit",
                lambda: new_scaler.fit(imputed_train),
            )
            for parameter_name in ("mean_", "var_", "scale_", "center_"):
                parameter = getattr(new_scaler, parameter_name, None)
                if parameter is not None:
                    _ensure_finite(parameter, "Scaling fit")
            _run_numeric_stage(
                "Training scaling transform",
                lambda: new_scaler.transform(imputed_train),
            )

        new_state: _FittedState = (
            imputation_strategy,
            scaling,
            new_imputer,
            new_scaler,
            X_train.columns.copy(),
        )
        self._state = new_state
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Impute and optionally scale with parameters learned by ``fit``."""
        _, _, imputer, scaler, columns = self._require_state()
        values = _validate_dataframe(X)
        expected = tuple(columns.tolist())
        actual = tuple(X.columns.tolist())
        if actual != expected:
            missing = [column for column in expected if column not in actual]
            extra = [column for column in actual if column not in expected]
            details = []
            if missing:
                details.append(f"missing columns: {missing}")
            if extra:
                details.append(f"unexpected columns: {extra}")
            if not missing and not extra:
                details.append("column order differs from the fitted order")
            raise ValueError(
                "X feature schema does not match fit: " + "; ".join(details)
            )

        imputed = _run_numeric_stage(
            "Imputation",
            lambda: imputer.transform(values),
        )
        if scaler is not None:
            transformed = _run_numeric_stage(
                "Scaling",
                lambda: scaler.transform(imputed),
            )
        else:
            transformed = imputed

        return pd.DataFrame(
            transformed.astype(np.float64, copy=False),
            index=X.index.copy(),
            columns=columns.copy(),
        )

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data, then transform that same frame."""
        self.fit(X_train)
        return self.transform(X_train)
