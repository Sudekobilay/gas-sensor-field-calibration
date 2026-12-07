"""Least-squares linear regression backed by a separate trainer."""

from typing import Any

import numpy as np

from ..training.trainers import LeastSquaresTrainer
from .base import BaseRegressor


class LinearRegression(BaseRegressor):
    """Single-output least-squares regression with an optional intercept.

    ``rcond=None`` delegates rank cutoff selection explicitly to
    ``numpy.linalg.lstsq``: NumPy uses its documented machine-precision and
    matrix-size based cutoff. A finite non-negative value can be supplied to
    control that cutoff. Rank-deficient designs use the least-squares solver's
    minimum-norm solution rather than normal equations.
    """

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        rcond: float | None = None,
        trainer: LeastSquaresTrainer | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(fit_intercept, bool):
            raise TypeError("fit_intercept must be a boolean")
        if rcond is not None:
            if isinstance(rcond, bool) or not isinstance(rcond, (int, float)):
                raise TypeError("rcond must be a non-negative real number or None")
            if not np.isfinite(rcond) or rcond < 0:
                raise ValueError("rcond must be finite and non-negative")
        if trainer is not None and not isinstance(trainer, LeastSquaresTrainer):
            raise TypeError("trainer must be a LeastSquaresTrainer")
        self.fit_intercept = fit_intercept
        self.rcond = None if rcond is None else float(rcond)
        self.trainer = trainer if trainer is not None else LeastSquaresTrainer()

    def _fit_validated(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_validation: np.ndarray | None,
        y_validation: np.ndarray | None,
    ) -> Any:
        if X_validation is not None or y_validation is not None:
            raise ValueError(
                "LinearRegression does not use validation data; omit both "
                "validation arguments"
            )
        return self.trainer.fit(
            X,
            y,
            fit_intercept=self.fit_intercept,
            rcond=self.rcond,
        )

    def _predict_validated(self, X: np.ndarray, state: Any) -> np.ndarray:
        coefficients, intercept, _, _ = state
        with np.errstate(over="raise", invalid="raise"):
            try:
                return X @ coefficients + intercept
            except FloatingPointError as error:
                raise ValueError("LinearRegression prediction overflowed") from error

    @property
    def coef_(self) -> np.ndarray:
        """Return a copy of fitted feature coefficients."""
        coefficients, _, _, _ = self._require_fitted()
        return coefficients.copy()

    @property
    def intercept_(self) -> float:
        """Return the fitted intercept (zero when disabled)."""
        _, intercept, _, _ = self._require_fitted()
        return float(intercept)

    @property
    def rank_(self) -> int:
        """Return the effective design-matrix rank reported by ``lstsq``."""
        _, _, rank, _ = self._require_fitted()
        return int(rank)

    @property
    def singular_values_(self) -> np.ndarray:
        """Return a copy of the design matrix singular values."""
        _, _, _, singular_values = self._require_fitted()
        return singular_values.copy()
