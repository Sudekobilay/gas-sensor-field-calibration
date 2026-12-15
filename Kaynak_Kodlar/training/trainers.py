"""Small training strategies for least-squares and PyTorch regressors."""

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class TrainingHistory:
    """Immutable epoch losses and early-stopping outcome for one fit call."""

    train_losses: tuple[float, ...]
    validation_losses: tuple[float, ...]
    best_epoch: int | None
    epochs_completed: int
    stopped_early: bool
    best_weights_restored: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.train_losses, tuple) or not isinstance(
            self.validation_losses, tuple
        ):
            raise TypeError("Training loss histories must be tuples")
        for history_name, losses in (
            ("train_losses", self.train_losses),
            ("validation_losses", self.validation_losses),
        ):
            for loss in losses:
                if isinstance(loss, bool) or not isinstance(loss, Real):
                    raise TypeError(f"{history_name} values must be real numbers")
                try:
                    finite = isfinite(loss)
                except (OverflowError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"{history_name} values must be finite and non-negative"
                    ) from error
                if not finite or loss < 0:
                    raise ValueError(
                        f"{history_name} values must be finite and non-negative"
                    )
        if isinstance(self.epochs_completed, bool) or not isinstance(
            self.epochs_completed, Integral
        ):
            raise TypeError("epochs_completed must be a positive integer")
        if not isinstance(self.stopped_early, bool):
            raise TypeError("stopped_early must be a bool")
        if self.best_weights_restored is not None and not isinstance(
            self.best_weights_restored, bool
        ):
            raise TypeError("best_weights_restored must be a bool or None")
        if self.best_epoch is not None and (
            isinstance(self.best_epoch, bool)
            or not isinstance(self.best_epoch, Integral)
        ):
            raise TypeError("best_epoch must be an integer or None")
        if self.epochs_completed <= 0:
            raise ValueError("epochs_completed must be positive")
        if len(self.train_losses) != self.epochs_completed:
            raise ValueError("train_losses must contain one value per epoch")
        if (
            self.validation_losses
            and len(self.validation_losses) != self.epochs_completed
        ):
            raise ValueError("validation_losses must contain one value per epoch")
        if not self.validation_losses:
            if self.best_epoch is not None or self.stopped_early:
                raise ValueError(
                    "best_epoch and early stopping require validation history"
                )
            if self.best_weights_restored is True:
                raise ValueError(
                    "best_weights_restored requires validation history"
                )
        else:
            if self.best_epoch is None:
                raise ValueError("best_epoch is required with validation history")
            if not 1 <= self.best_epoch <= self.epochs_completed:
                raise ValueError("best_epoch must be within the completed epochs")
            expected_best_epoch = min(
                range(1, self.epochs_completed + 1),
                key=lambda epoch: self.validation_losses[epoch - 1],
            )
            if self.best_epoch != expected_best_epoch:
                raise ValueError(
                    "best_epoch must identify the minimum validation loss"
                )


@runtime_checkable
class NetworkTrainer(Protocol):
    """Structural contract for training a supplied neural network factory."""

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        network_factory: Callable[[], nn.Module],
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
    ) -> nn.Module:
        """Return a fitted network; validation remains optional for trainers."""


class LeastSquaresTrainer:
    """Solve linear least squares with ``numpy.linalg.lstsq`` (not normal equations)."""

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        fit_intercept: bool,
        rcond: float | None,
    ) -> tuple[np.ndarray, float, int, np.ndarray]:
        """Return coefficients, intercept, effective rank and singular values."""
        design = np.column_stack((np.ones(X.shape[0]), X)) if fit_intercept else X
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    solution, _, rank, singular_values = np.linalg.lstsq(
                        design,
                        y,
                        rcond=rcond,
                    )
        except (np.linalg.LinAlgError, FloatingPointError, RuntimeWarning) as error:
            raise ValueError("Least-squares fitting failed numerically") from error
        if not np.isfinite(solution).all() or not np.isfinite(singular_values).all():
            raise ValueError("Least-squares fitting produced non-finite parameters")
        if fit_intercept:
            intercept = float(solution[0])
            coefficients = solution[1:].copy()
        else:
            intercept = 0.0
            coefficients = solution.copy()
        return coefficients, intercept, int(rank), singular_values.copy()


class TorchTrainer:
    """Train a supplied network with an explicit optimizer and deterministic seed.

    Training uses CPU float64 tensors and mean squared error. When validation
    data is supplied, its loss is recorded each epoch and can drive early
    stopping through ``patience`` and ``min_delta``. The best validation-loss
    weights are restored after training, and a :class:`TrainingHistory` is
    available after a successful fit. This trainer does not provide checkpoint
    files or experiment-management/reporting facilities.
    """

    def __init__(
        self,
        *,
        optimizer: str,
        learning_rate: float,
        epochs: int,
        batch_size: int | None = None,
        seed: int,
        patience: int | None = None,
        min_delta: Real = 0.0,
    ) -> None:
        if not isinstance(optimizer, str):
            raise TypeError("optimizer must be a string")
        if optimizer not in {"adam", "sgd", "rprop"}:
            raise ValueError("optimizer must be 'adam', 'sgd' or 'rprop'")
        if isinstance(learning_rate, bool) or not isinstance(
            learning_rate, (int, float)
        ):
            raise TypeError("learning_rate must be a positive finite number")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        if isinstance(epochs, bool) or not isinstance(epochs, int):
            raise TypeError("epochs must be a positive integer")
        if epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer or None")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        if patience is not None and (
            isinstance(patience, bool) or not isinstance(patience, Integral)
        ):
            raise TypeError("patience must be None or a positive integer")
        if patience is not None and patience <= 0:
            raise ValueError("patience must be None or a positive integer")
        if isinstance(min_delta, (bool, complex, np.complexfloating)) or not isinstance(
            min_delta, Real
        ):
            raise TypeError("min_delta must be a finite, non-negative real number")
        try:
            min_delta_value = float(min_delta)
        except (OverflowError, ValueError) as error:
            raise ValueError(
                "min_delta must be a finite, non-negative real number"
            ) from error
        if not isfinite(min_delta_value) or min_delta_value < 0:
            raise ValueError("min_delta must be a finite, non-negative real number")
        self.optimizer = optimizer
        self.learning_rate = float(learning_rate)
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.patience = None if patience is None else int(patience)
        self.min_delta = min_delta_value
        self._history: TrainingHistory | None = None

    @property
    def history_(self) -> TrainingHistory | None:
        """Return the history from the last successful fit, if any."""
        return self._history

    @staticmethod
    def _evaluate_loss(
        network: nn.Module,
        X: torch.Tensor,
        y: torch.Tensor,
        split_name: str,
    ) -> float:
        """Evaluate complete split loss without gradients or optimizer updates."""
        network.eval()
        with torch.no_grad():
            predictions = network(X)
            if predictions.shape != y.shape:
                raise ValueError(
                    f"Network prediction shape {tuple(predictions.shape)} does not "
                    f"match {split_name} target tensor shape {tuple(y.shape)}"
                )
            loss = torch.mean((predictions - y) ** 2)
        if not torch.isfinite(loss):
            raise ValueError(f"{split_name} loss is not finite")
        return float(loss.item())

    @staticmethod
    def _validated_array(
        values: np.ndarray,
        name: str,
        *,
        dimensions: int,
    ) -> np.ndarray:
        """Validate a numeric array and ensure its values fit in float64."""
        if not isinstance(values, np.ndarray):
            raise TypeError(f"{name} must be a NumPy array")
        if values.ndim != dimensions:
            raise ValueError(f"{name} must be {dimensions}-dimensional")
        if values.dtype.kind not in "iuf":
            if values.dtype.kind == "b":
                raise TypeError(f"{name} must not contain boolean values")
            if values.dtype.kind == "c":
                raise TypeError(f"{name} must contain real numeric values")
            raise TypeError(f"{name} must contain real numeric values")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with np.errstate(over="raise", invalid="raise"):
                    converted = np.asarray(values, dtype=np.float64)
        except (
            OverflowError,
            FloatingPointError,
            RuntimeWarning,
            ValueError,
        ) as error:
            raise ValueError(
                f"{name} cannot be represented as finite float64"
            ) from error
        if not np.isfinite(converted).all():
            raise ValueError(f"{name} cannot be represented as finite float64")
        return converted

    def _fit_with_rng_isolation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        network_factory: Callable[[], nn.Module],
        X_validation: np.ndarray | None,
        y_validation: np.ndarray | None,
    ) -> nn.Module:
        """Construct and train a network within the caller's isolated RNG scope."""
        X_tensor = torch.tensor(X, dtype=torch.float64, device="cpu")
        y_tensor = torch.tensor(
            y.reshape(-1, 1),
            dtype=torch.float64,
            device="cpu",
        )
        validation_X_tensor: torch.Tensor | None = None
        validation_y_tensor: torch.Tensor | None = None
        if X_validation is not None and y_validation is not None:
            validation_X_tensor = torch.tensor(
                X_validation,
                dtype=torch.float64,
                device="cpu",
            )
            validation_y_tensor = torch.tensor(
                y_validation.reshape(-1, 1),
                dtype=torch.float64,
                device="cpu",
            )
        batch_size = self.batch_size or len(X_tensor)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        network = network_factory().to(device="cpu", dtype=torch.float64)

        # RPROP (De Vito et al. 2008) uses only gradient signs; it is meant
        # for full-batch updates, so callers should leave batch_size=None.
        optimizer_type = {
            "adam": torch.optim.Adam,
            "sgd": torch.optim.SGD,
            "rprop": torch.optim.Rprop,
        }[self.optimizer]
        optimizer = optimizer_type(network.parameters(), lr=self.learning_rate)
        train_losses: list[float] = []
        validation_losses: list[float] = []
        best_validation_loss = float("inf")
        stopping_reference = float("inf")
        best_epoch: int | None = None
        best_state: dict[str, torch.Tensor] | None = None
        epochs_without_improvement = 0
        stopped_early = False

        for epoch in range(1, self.epochs + 1):
            network.train()
            order = torch.randperm(len(X_tensor), generator=generator)
            for start in range(0, len(order), batch_size):
                batch_indices = order[start : start + batch_size]
                batch_targets = y_tensor[batch_indices]
                optimizer.zero_grad(set_to_none=True)
                predictions = network(X_tensor[batch_indices])
                if predictions.shape != batch_targets.shape:
                    raise ValueError(
                        "Network prediction shape "
                        f"{tuple(predictions.shape)} does not match target tensor "
                        f"shape {tuple(batch_targets.shape)}"
                    )
                loss = torch.mean((predictions - batch_targets) ** 2)
                if not torch.isfinite(loss):
                    raise ValueError("MLP training produced a non-finite loss")
                loss.backward()
                for parameter in network.parameters():
                    if parameter.grad is not None and not torch.isfinite(
                        parameter.grad
                    ).all():
                        raise ValueError("MLP training produced non-finite gradients")
                optimizer.step()
                if any(
                    not torch.isfinite(parameter).all()
                    for parameter in network.parameters()
                ):
                    raise ValueError("MLP training produced non-finite parameters")

            train_losses.append(
                self._evaluate_loss(network, X_tensor, y_tensor, "Training")
            )
            if validation_X_tensor is not None and validation_y_tensor is not None:
                validation_loss = self._evaluate_loss(
                    network,
                    validation_X_tensor,
                    validation_y_tensor,
                    "Validation",
                )
                validation_losses.append(validation_loss)

                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_epoch = epoch
                    best_state = {
                        name: tensor.detach().clone()
                        for name, tensor in network.state_dict().items()
                    }

                meaningful_improvement = (
                    validation_loss < stopping_reference
                    and stopping_reference - validation_loss >= self.min_delta
                )
                if meaningful_improvement:
                    stopping_reference = validation_loss
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if (
                        self.patience is not None
                        and epochs_without_improvement >= self.patience
                    ):
                        stopped_early = True
                        break

        best_weights_restored = False
        if best_state is not None:
            network.load_state_dict(best_state)
            best_weights_restored = True
        network.eval()
        history = TrainingHistory(
            train_losses=tuple(train_losses),
            validation_losses=tuple(validation_losses),
            best_epoch=best_epoch,
            epochs_completed=len(train_losses),
            stopped_early=stopped_early,
            best_weights_restored=best_weights_restored,
        )
        self._history = history
        return network

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        network_factory: Callable[[], nn.Module],
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
        input_dimensions: int = 2,
    ) -> nn.Module:
        """Train and return a candidate network; validation only monitors loss.

        Training history is committed only after training and best-weight
        restoration complete successfully. The return type remains the fitted
        network for compatibility with existing trainer callers. Tabular
        callers use two-dimensional inputs by default; sequence callers may
        explicitly request three-dimensional inputs.
        """
        if not callable(network_factory):
            raise TypeError("network_factory must be callable")
        if (
            isinstance(input_dimensions, bool)
            or not isinstance(input_dimensions, int)
            or input_dimensions not in {2, 3}
        ):
            raise ValueError("input_dimensions must be 2 or 3")
        X = self._validated_array(X, "X", dimensions=input_dimensions)
        y = self._validated_array(y, "y", dimensions=1)
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one training example")
        if any(size == 0 for size in X.shape[1:]):
            raise ValueError("X must contain at least one feature per sample")
        if y.shape[0] == 0:
            raise ValueError("y must contain at least one training target")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if (X_validation is None) != (y_validation is None):
            raise ValueError(
                "X_validation and y_validation must be provided together"
            )
        if self.patience is not None and X_validation is None:
            raise ValueError("Validation data is required when patience is enabled")
        X_validation_values: np.ndarray | None = None
        y_validation_values: np.ndarray | None = None
        if X_validation is not None and y_validation is not None:
            X_validation_values = self._validated_array(
                X_validation,
                "X_validation",
                dimensions=input_dimensions,
            )
            y_validation_values = self._validated_array(
                y_validation,
                "y_validation",
                dimensions=1,
            )
            if X_validation_values.shape[0] == 0:
                raise ValueError("X_validation must contain at least one example")
            if X_validation_values.shape[1:] != X.shape[1:]:
                if input_dimensions == 2:
                    raise ValueError(
                        "X_validation feature count must match training X"
                    )
                raise ValueError(
                    "X_validation sample shape must match training X"
                )
            if y_validation_values.shape[0] == 0:
                raise ValueError("y_validation must contain at least one target")
            if X_validation_values.shape[0] != y_validation_values.shape[0]:
                raise ValueError(
                    "X_validation and y_validation must contain the same number "
                    "of samples"
                )
        # Isolate initialization and every training-time random operation.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            return self._fit_with_rng_isolation(
                X,
                y,
                network_factory=network_factory,
                X_validation=X_validation_values,
                y_validation=y_validation_values,
            )
