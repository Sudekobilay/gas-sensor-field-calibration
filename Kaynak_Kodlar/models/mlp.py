"""Configurable PyTorch MLP architecture with externally supplied trainer."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import Any

import numpy as np
import torch
from torch import nn

from ..training.trainers import NetworkTrainer, TrainingHistory
from .base import BaseRegressor

_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
}


@dataclass(frozen=True)
class _MLPFittedState:
    """One atomically committed network and its optional trainer history."""

    network: nn.Module
    history: TrainingHistory | None


class MLP(BaseRegressor):
    """Fully connected single-output regressor; training is delegated.

    Layer widths and input/output dimensions are not fixed. Hidden layers use
    the configured activation; the output layer is linear for regression.
    A network trainer is mandatory so optimizer and training-loop choices
    remain outside the architecture.
    """

    def __init__(
        self,
        trainer: NetworkTrainer,
        *,
        hidden_layers: Sequence[int] = (32, 16),
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if not isinstance(trainer, NetworkTrainer):
            raise TypeError(
                "trainer must implement the neural network trainer interface"
            )
        if isinstance(hidden_layers, (str, bytes)) or not isinstance(
            hidden_layers, Sequence
        ):
            raise TypeError("hidden_layers must be a sequence of positive integers")
        if not hidden_layers:
            raise ValueError("hidden_layers must contain at least one layer")
        if any(
            isinstance(width, bool) or not isinstance(width, int) or width <= 0
            for width in hidden_layers
        ):
            raise ValueError("hidden layer widths must be positive integers")
        if not isinstance(activation, str):
            raise TypeError("activation must be a string")
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {sorted(_ACTIVATIONS)}"
            )
        self.trainer = trainer
        self.hidden_layers = tuple(hidden_layers)
        self.activation = activation

    def _network_factory(self, input_size: int, output_size: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        previous_size = input_size
        activation_factory = _ACTIVATIONS[self.activation]
        for width in self.hidden_layers:
            layers.append(nn.Linear(previous_size, width, dtype=torch.float64))
            layers.append(activation_factory())
            previous_size = width
        layers.append(nn.Linear(previous_size, output_size, dtype=torch.float64))
        return nn.Sequential(*layers)

    def _fit_validated(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_validation: np.ndarray | None,
        y_validation: np.ndarray | None,
    ) -> _MLPFittedState:
        def network_factory() -> nn.Sequential:
            return self._network_factory(X.shape[1], 1)

        if X_validation is None and y_validation is None:
            network = self.trainer.fit(
                X,
                y,
                network_factory=network_factory,
            )
        else:
            try:
                parameters = signature(self.trainer.fit).parameters
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "The configured trainer's validation support cannot be "
                    "inspected"
                ) from error
            accepts_extra_keywords = any(
                parameter.kind == Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
            if not accepts_extra_keywords and not {
                "X_validation",
                "y_validation",
            }.issubset(parameters):
                raise ValueError(
                    "The configured trainer does not support validation data"
                )
            assert X_validation is not None and y_validation is not None
            network = self.trainer.fit(
                X,
                y,
                network_factory=network_factory,
                X_validation=X_validation,
                y_validation=y_validation,
            )

        history = getattr(self.trainer, "history_", None)
        if history is not None and not isinstance(history, TrainingHistory):
            raise TypeError("trainer.history_ must be a TrainingHistory or None")
        if X_validation is not None and history is None:
            raise ValueError(
                "The configured trainer must expose TrainingHistory when "
                "validation data is used"
            )
        return _MLPFittedState(network=network, history=history)

    def _predict_validated(self, X: np.ndarray, state: Any) -> np.ndarray:
        state.network.eval()
        values = torch.as_tensor(X, dtype=torch.float64, device="cpu")
        with torch.no_grad():
            return state.network(values).reshape(-1).cpu().numpy()

    @property
    def network_(self) -> nn.Module:
        """Return an independent fitted-network snapshot.

        The snapshot can be inspected or serialized (for example through its
        ``state_dict``), but modifying it cannot mutate this estimator's state.
        """
        return deepcopy(self._require_fitted().network)

    @property
    def history_(self) -> TrainingHistory | None:
        """Return the immutable history committed with the fitted network."""
        return self._require_fitted().history

    @property
    def best_epoch_(self) -> int | None:
        """Return the 1-based best validation epoch, or None without history."""
        history = self.history_
        return None if history is None else history.best_epoch
