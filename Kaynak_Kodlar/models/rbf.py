"""Gaussian RBF regression as an independent pointwise baseline."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

from ..metrics.metrics import calculate_regression_metrics
from ..training.trainers import LeastSquaresTrainer
from .base import BaseRegressor

DEFAULT_N_CENTERS: tuple[int, ...] = (8, 16, 32, 64)
DEFAULT_WIDTH_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 2.0)
DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.000001, 0.0001, 0.01, 1.0)
KMEANS_N_INIT = 10
KMEANS_ALGORITHM = "lloyd"
SAFE_POINTWISE_FEATURES = (
    "PT08.S1(CO)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
)


@dataclass(frozen=True)
class _RBFFittedState:
    centers: np.ndarray
    sigma: float
    base_width: float
    width_multiplier: float
    alpha: float
    coefficients: np.ndarray
    intercept: float
    invalid_candidates: tuple[dict[str, object], ...]


def _gaussian_activations(
    X: np.ndarray,
    centers: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Create Gaussian basis values using the configured global width."""
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian width sigma must be finite and positive")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            denominator = 2.0 * sigma * sigma
            if not isfinite(denominator) or denominator <= 0:
                raise ValueError("Gaussian width denominator is invalid")
            differences = X[:, None, :] - centers[None, :, :]
            squared_distances = np.sum(differences * differences, axis=2)
            activations = np.exp(-squared_distances / denominator)
    except FloatingPointError as error:
        raise ValueError("Gaussian activation calculation overflowed") from error
    if not np.isfinite(activations).all():
        raise ValueError("Gaussian activations contain non-finite values")
    return activations


def _candidate_values(
    values: Sequence[object],
    name: str,
    *,
    integer: bool = False,
    allow_zero: bool = False,
) -> tuple[int, ...] | tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a non-empty sequence")
    try:
        candidates = tuple(values)
    except TypeError as error:
        raise TypeError(f"{name} must be a non-empty sequence") from error
    if not candidates:
        raise ValueError(f"{name} must not be empty")

    normalized: list[int] | list[float] = []
    for value in candidates:
        if integer:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} values must be positive integers")
            converted = int(value)
            if converted <= 0:
                raise ValueError(f"{name} values must be positive integers")
            normalized.append(converted)
            continue

        if isinstance(value, (bool, complex, np.complexfloating)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} values must be real numbers")
        converted_float = float(value)
        if not isfinite(converted_float) or (
            converted_float < 0 if allow_zero else converted_float <= 0
        ):
            requirement = "non-negative" if allow_zero else "finite and positive"
            raise ValueError(f"{name} values must be {requirement}")
        normalized.append(converted_float)

    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} values must not contain duplicates")
    return tuple(normalized)


class RBFRegressor(BaseRegressor):
    """Gaussian RBF regressor with train-only K-Means and validation selection.

    The model accepts only the project's six safe pointwise sensor features.
    Input scaling is external and must use the shared train-fitted preprocessing
    pipeline. Centers and output coefficients are fitted exclusively to train
    observations; validation data selects hyperparameters but is not refit.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        n_centers_candidates: Sequence[int] = DEFAULT_N_CENTERS,
        width_multiplier_candidates: Sequence[float] = DEFAULT_WIDTH_MULTIPLIERS,
        alpha_candidates: Sequence[float] = DEFAULT_ALPHAS,
        trainer: LeastSquaresTrainer | None = None,
    ) -> None:
        super().__init__()
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an integer")
        if seed < 0:
            raise ValueError("seed must be non-negative for scikit-learn K-Means")
        self.seed = int(seed)
        self.n_centers_candidates = _candidate_values(
            n_centers_candidates, "n_centers_candidates", integer=True
        )
        self.width_multiplier_candidates = _candidate_values(
            width_multiplier_candidates,
            "width_multiplier_candidates",
        )
        self.alpha_candidates = _candidate_values(
            alpha_candidates,
            "alpha_candidates",
            allow_zero=True,
        )
        if trainer is not None and not isinstance(trainer, LeastSquaresTrainer):
            raise TypeError("trainer must be a LeastSquaresTrainer")
        self.trainer = trainer if trainer is not None else LeastSquaresTrainer()

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        X_validation: pd.DataFrame | None = None,
        y_validation: pd.Series | None = None,
    ) -> "RBFRegressor":
        """Validate safe feature names and require validation for selection."""
        if (X_validation is None) != (y_validation is None):
            raise ValueError(
                "RBFRegressor requires both X_validation and y_validation"
            )
        if X_validation is None:
            raise ValueError(
                "RBFRegressor requires a validation pair for hyperparameter selection"
            )
        self._validate_safe_feature_names(X)
        self._validate_safe_feature_names(X_validation)
        return super().fit(
            X,
            y,
            X_validation=X_validation,
            y_validation=y_validation,
        )

    @staticmethod
    def _validate_safe_feature_names(X: object) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        unsafe = [column for column in X.columns if column not in SAFE_POINTWISE_FEATURES]
        if unsafe:
            raise ValueError(f"RBFRegressor received unsafe features: {unsafe}")

    def _fit_validated(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_validation: np.ndarray | None,
        y_validation: np.ndarray | None,
    ) -> _RBFFittedState:
        if X_validation is None or y_validation is None:
            raise ValueError(
                "RBFRegressor requires a validation pair for hyperparameter selection"
            )

        invalid: list[dict[str, object]] = []
        best_key: tuple[float, float, int, float, float] | None = None
        best_state: _RBFFittedState | None = None
        distinct_train_rows = np.unique(X, axis=0).shape[0]

        for n_centers in self.n_centers_candidates:
            if n_centers > len(X):
                invalid.append(
                    self._invalid_record(
                        n_centers,
                        None,
                        None,
                        "n_centers exceeds the number of train observations",
                    )
                )
                continue
            if n_centers > distinct_train_rows:
                invalid.append(
                    self._invalid_record(
                        n_centers,
                        None,
                        None,
                        "n_centers exceeds the number of distinct train rows",
                    )
                )
                continue

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator = KMeans(
                        n_clusters=n_centers,
                        random_state=self.seed,
                        n_init=KMEANS_N_INIT,
                        algorithm=KMEANS_ALGORITHM,
                    ).fit(X)
            except ConvergenceWarning as error:
                invalid.append(
                    self._invalid_record(n_centers, None, None, str(error))
                )
                continue

            centers = np.asarray(estimator.cluster_centers_, dtype=np.float64)
            if centers.shape != (n_centers, X.shape[1]) or not np.isfinite(
                centers
            ).all():
                invalid.append(
                    self._invalid_record(
                        n_centers, None, None, "K-Means returned invalid centers"
                    )
                )
                continue
            if np.unique(centers, axis=0).shape[0] != n_centers:
                invalid.append(
                    self._invalid_record(
                        n_centers,
                        None,
                        None,
                        "K-Means centers are repeated",
                    )
                )
                continue

            base_width = self._base_width(centers)
            if base_width is None:
                invalid.append(
                    self._invalid_record(
                        n_centers,
                        None,
                        None,
                        "center nearest-neighbor distances do not define a "
                        "finite positive base width",
                    )
                )
                continue

            for width_multiplier in self.width_multiplier_candidates:
                sigma = base_width * width_multiplier
                if not isfinite(sigma) or sigma <= 0:
                    for alpha in self.alpha_candidates:
                        invalid.append(
                            self._invalid_record(
                                n_centers,
                                width_multiplier,
                                alpha,
                                "sigma is not finite and positive",
                            )
                        )
                    continue

                try:
                    phi_train = _gaussian_activations(X, centers, sigma)
                    phi_validation = _gaussian_activations(
                        X_validation, centers, sigma
                    )
                except ValueError as error:
                    for alpha in self.alpha_candidates:
                        invalid.append(
                            self._invalid_record(
                                n_centers, width_multiplier, alpha, str(error)
                            )
                        )
                    continue

                for alpha in self.alpha_candidates:
                    try:
                        coefficients, intercept = self._fit_output(
                            phi_train, y, alpha
                        )
                        with np.errstate(over="raise", invalid="raise"):
                            validation_predictions = (
                                phi_validation @ coefficients + intercept
                            )
                        metrics = calculate_regression_metrics(
                            y_validation, validation_predictions
                        )
                    except (FloatingPointError, ValueError) as error:
                        invalid.append(
                            self._invalid_record(
                                n_centers, width_multiplier, alpha, str(error)
                            )
                        )
                        continue

                    key = (
                        metrics["mae"],
                        metrics["rmse"],
                        n_centers,
                        width_multiplier,
                        alpha,
                    )
                    if best_key is None or key < best_key:
                        best_key = key
                        best_state = _RBFFittedState(
                            centers=centers.copy(),
                            sigma=float(sigma),
                            base_width=float(base_width),
                            width_multiplier=float(width_multiplier),
                            alpha=float(alpha),
                            coefficients=coefficients.copy(),
                            intercept=float(intercept),
                            invalid_candidates=(),
                        )

        if best_state is None:
            summary = "; ".join(
                f"k={item['n_centers']}: {item['reason']}" for item in invalid[:5]
            )
            raise ValueError(
                "No valid RBF hyperparameter candidate was found"
                + (f"; invalid candidates: {summary}" if summary else "")
            )
        return _RBFFittedState(
            centers=best_state.centers,
            sigma=best_state.sigma,
            base_width=best_state.base_width,
            width_multiplier=best_state.width_multiplier,
            alpha=best_state.alpha,
            coefficients=best_state.coefficients,
            intercept=best_state.intercept,
            invalid_candidates=tuple(invalid),
        )

    @staticmethod
    def _invalid_record(
        n_centers: int,
        width_multiplier: float | None,
        alpha: float | None,
        reason: str,
    ) -> dict[str, object]:
        return {
            "n_centers": n_centers,
            "width_multiplier": width_multiplier,
            "alpha": alpha,
            "reason": reason,
        }

    @staticmethod
    def _base_width(centers: np.ndarray) -> float | None:
        if len(centers) < 2:
            return None
        try:
            with np.errstate(over="raise", invalid="raise"):
                differences = centers[:, None, :] - centers[None, :, :]
                distances = np.sqrt(np.sum(differences * differences, axis=2))
        except FloatingPointError:
            return None
        np.fill_diagonal(distances, np.inf)
        nearest = np.min(distances, axis=1)
        if not np.isfinite(nearest).all() or np.any(nearest <= 0):
            return None
        width = float(np.median(nearest))
        return width if isfinite(width) and width > 0 else None

    def _fit_output(
        self,
        phi: np.ndarray,
        y: np.ndarray,
        alpha: float,
    ) -> tuple[np.ndarray, float]:
        if alpha == 0:
            coefficients, intercept, _, _ = self.trainer.fit(
                phi,
                y,
                fit_intercept=True,
                rcond=None,
            )
            return coefficients, intercept

        # This minimizes (1/n)||Phi w + b - y||^2 + alpha||w||^2;
        # the augmented penalty has no intercept column.
        n_rows, n_centers = phi.shape
        design = np.column_stack((np.ones(n_rows, dtype=np.float64), phi))
        penalty = np.zeros((n_centers, n_centers + 1), dtype=np.float64)
        penalty[:, 1:] = np.sqrt(n_rows * alpha) * np.eye(n_centers)
        augmented_design = np.vstack((design, penalty))
        augmented_target = np.concatenate((y, np.zeros(n_centers, dtype=np.float64)))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    solution, _, _, _ = np.linalg.lstsq(
                        augmented_design,
                        augmented_target,
                        rcond=None,
                    )
        except (np.linalg.LinAlgError, FloatingPointError, RuntimeWarning) as error:
            raise ValueError("RBF Ridge output solve failed numerically") from error
        if not np.isfinite(solution).all():
            raise ValueError("RBF Ridge output solve produced non-finite values")
        return solution[1:].copy(), float(solution[0])

    def _predict_validated(self, X: np.ndarray, state: _RBFFittedState) -> np.ndarray:
        activations = _gaussian_activations(X, state.centers, state.sigma)
        with np.errstate(over="raise", invalid="raise"):
            try:
                return activations @ state.coefficients + state.intercept
            except FloatingPointError as error:
                raise ValueError("RBF prediction overflowed") from error

    @property
    def centers_(self) -> np.ndarray:
        return self._require_fitted().centers.copy()

    @property
    def n_centers_(self) -> int:
        return int(len(self._require_fitted().centers))

    @property
    def base_width_(self) -> float:
        return float(self._require_fitted().base_width)

    @property
    def sigma_(self) -> float:
        return float(self._require_fitted().sigma)

    @property
    def width_multiplier_(self) -> float:
        return float(self._require_fitted().width_multiplier)

    @property
    def alpha_(self) -> float:
        return float(self._require_fitted().alpha)

    @property
    def coefficients_(self) -> np.ndarray:
        return self._require_fitted().coefficients.copy()

    @property
    def intercept_(self) -> float:
        return float(self._require_fitted().intercept)

    @property
    def invalid_candidates_(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(item) for item in self._require_fitted().invalid_candidates)
