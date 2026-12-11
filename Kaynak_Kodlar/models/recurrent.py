"""Small 3D sequence-regressor adapter for recurrent PyTorch networks."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from ..data.sequences import SEQUENCE_FEATURE_COLUMNS
from ..training.trainers import TorchTrainer, TrainingHistory

SEQUENCE_WINDOW_LENGTH = 6
SEQUENCE_INPUT_SIZE = len(SEQUENCE_FEATURE_COLUMNS)
RECURRENT_HIDDEN_SIZE = 32


class _LastStepRegressor(nn.Module):
    """Apply one recurrent layer and regress from its final output."""

    def __init__(self, recurrent_layer: type[nn.Module]) -> None:
        super().__init__()
        self.recurrent = recurrent_layer(
            input_size=SEQUENCE_INPUT_SIZE,
            hidden_size=RECURRENT_HIDDEN_SIZE,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
            dtype=torch.float64,
        )
        self.output = nn.Linear(
            RECURRENT_HIDDEN_SIZE,
            1,
            dtype=torch.float64,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.recurrent(values)
        return self.output(outputs[:, -1, :])


class RecurrentRegressor:
    """Train and predict from validated ``(N, 6, 6)`` sequence arrays.

    This deliberately does not inherit :class:`BaseRegressor`: the latter's
    public contract is a two-dimensional pandas DataFrame, whereas recurrent
    models consume the existing sequence tensors directly.
    """

    model_name: str
    recurrent_layer: type[nn.Module]

    def __init__(self, trainer: TorchTrainer) -> None:
        if not isinstance(trainer, TorchTrainer):
            raise TypeError("trainer must be a TorchTrainer")
        self.trainer = trainer
        self._network: nn.Module | None = None
        self._history: TrainingHistory | None = None

    @staticmethod
    def _validate_X(values: object, name: str) -> np.ndarray:
        if not isinstance(values, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array")
        if values.ndim != 3:
            raise ValueError(f"{name} must have shape (N, 6, 6)")
        if values.shape[0] == 0 or values.shape[1:] != (
            SEQUENCE_WINDOW_LENGTH,
            SEQUENCE_INPUT_SIZE,
        ):
            raise ValueError(
                f"{name} must have non-empty shape (N, 6, 6), got {values.shape}"
            )
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite real numeric values")
        with np.errstate(over="ignore", invalid="ignore"):
            converted = np.asarray(values, dtype=np.float64)
        if not np.isfinite(converted).all():
            raise ValueError(f"{name} cannot be represented as finite float64")
        return converted

    @staticmethod
    def _validate_y(values: object, name: str, row_count: int) -> np.ndarray:
        if not isinstance(values, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array")
        if values.ndim != 1 or len(values) != row_count:
            raise ValueError(f"{name} must have shape ({row_count},)")
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain finite real numeric values")
        with np.errstate(over="ignore", invalid="ignore"):
            converted = np.asarray(values, dtype=np.float64)
        if not np.isfinite(converted).all():
            raise ValueError(f"{name} cannot be represented as finite float64")
        return converted

    def _network_factory(self) -> nn.Module:
        return _LastStepRegressor(self.recurrent_layer)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
    ) -> RecurrentRegressor:
        train_X = self._validate_X(X, "X")
        train_y = self._validate_y(y, "y", len(train_X))
        if (X_validation is None) != (y_validation is None):
            raise ValueError("X_validation and y_validation must be provided together")

        validation_X: np.ndarray | None = None
        validation_y: np.ndarray | None = None
        if X_validation is not None and y_validation is not None:
            validation_X = self._validate_X(X_validation, "X_validation")
            validation_y = self._validate_y(
                y_validation, "y_validation", len(validation_X)
            )

        network = self.trainer.fit(
            train_X,
            train_y,
            network_factory=self._network_factory,
            X_validation=validation_X,
            y_validation=validation_y,
            input_dimensions=3,
        )
        history = self.trainer.history_
        if history is not None and not isinstance(history, TrainingHistory):
            raise TypeError("trainer.history_ must be a TrainingHistory or None")
        self._network = network
        self._history = history
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._network is None:
            raise RuntimeError("RecurrentRegressor must be fitted before predict")
        values = self._validate_X(X, "X")
        self._network.eval()
        with torch.no_grad():
            predictions = self._network(
                torch.as_tensor(values, dtype=torch.float64, device="cpu")
            ).reshape(-1)
        result = predictions.cpu().numpy()
        if result.shape != (len(values),) or not np.isfinite(result).all():
            raise ValueError("Recurrent model produced invalid predictions")
        return result

    @property
    def history_(self) -> TrainingHistory | None:
        if self._network is None:
            raise RuntimeError("RecurrentRegressor must be fitted before history_")
        return self._history

    @property
    def network_(self) -> nn.Module:
        if self._network is None:
            raise RuntimeError("RecurrentRegressor must be fitted before network_")
        return deepcopy(self._network)

    @property
    def parameter_count_(self) -> int:
        return sum(parameter.numel() for parameter in self.network_.parameters())
