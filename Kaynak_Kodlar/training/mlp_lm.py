"""Full-batch Levenberg-Marquardt trainer for small PyTorch MLPs."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite, sqrt
from numbers import Integral, Real
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .trainers import TorchTrainer, TrainingHistory


class MLPLMTrainer:
    """Train an MLP with damped Gauss-Newton/Levenberg-Marquardt steps.

    The objective is mean squared error. Each trial solves the damped
    least-squares system with QR; validation is evaluated only after an
    accepted training step and never enters the residual/Jacobian.
    """

    def __init__(
        self,
        *,
        seed: int,
        max_iterations: int = 100,
        initial_damping: float = 1e-3,
        min_damping: float = 1e-12,
        max_damping: float = 1e12,
        damping_increase: float = 10.0,
        damping_decrease: float = 0.3,
        max_damping_trials: int = 10,
        patience: int | None = 20,
        min_delta: float = 0.0,
        gradient_tolerance: float = 1e-10,
        jacobian_chunk_size: int = 64,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        for name, value in (
            ("max_iterations", max_iterations),
            ("max_damping_trials", max_damping_trials),
            ("jacobian_chunk_size", jacobian_chunk_size),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if patience is not None and (
            isinstance(patience, bool) or not isinstance(patience, Integral) or patience <= 0
        ):
            raise ValueError("patience must be a positive integer or None")
        if isinstance(min_delta, bool) or not isinstance(min_delta, Real):
            raise TypeError("min_delta must be a finite non-negative number")
        if not isfinite(float(min_delta)) or min_delta < 0:
            raise ValueError("min_delta must be a finite non-negative number")
        values = {
            "initial_damping": initial_damping,
            "min_damping": min_damping,
            "max_damping": max_damping,
            "damping_increase": damping_increase,
            "damping_decrease": damping_decrease,
            "gradient_tolerance": gradient_tolerance,
        }
        if any(
            isinstance(value, bool) or not isinstance(value, Real) or not isfinite(float(value))
            for value in values.values()
        ):
            raise ValueError("LM numerical settings must be finite real values")
        if not 0 < min_damping <= initial_damping <= max_damping:
            raise ValueError("damping must satisfy 0 < min <= initial <= max")
        if damping_increase <= 1 or not 0 < damping_decrease < 1:
            raise ValueError("damping factors require increase > 1 and 0 < decrease < 1")
        if gradient_tolerance < 0:
            raise ValueError("gradient_tolerance must be non-negative")

        self.seed = seed
        self.max_iterations = int(max_iterations)
        self.initial_damping = float(initial_damping)
        self.min_damping = float(min_damping)
        self.max_damping = float(max_damping)
        self.damping_increase = float(damping_increase)
        self.damping_decrease = float(damping_decrease)
        self.max_damping_trials = int(max_damping_trials)
        self.patience = None if patience is None else int(patience)
        self.min_delta = float(min_delta)
        self.gradient_tolerance = float(gradient_tolerance)
        self.jacobian_chunk_size = int(jacobian_chunk_size)
        self.history_: TrainingHistory | None = None
        self.training_time_: float | None = None
        self.initial_damping_: float | None = None
        self.final_damping_: float | None = None
        self.accepted_steps_: int | None = None
        self.rejected_steps_: int | None = None
        self.iterations_: int | None = None
        self.stop_reason_: str | None = None
        self.best_validation_step_: int | None = None

    @staticmethod
    def _parameters(network: nn.Module) -> tuple[nn.Parameter, ...]:
        layers = [module for module in network.modules() if isinstance(module, nn.Linear)]
        if not layers:
            raise ValueError("MLPLMTrainer requires a network with Linear layers")
        ordered = tuple(parameter for layer in layers for parameter in (layer.weight, layer.bias))
        if any(parameter is None for parameter in ordered):
            raise ValueError("Every Linear layer must have a bias")
        if any(parameter.dtype != torch.float64 for parameter in ordered):
            raise ValueError("MLPLMTrainer requires float64 Linear parameters")
        return ordered

    @classmethod
    def _parameter_vector(cls, network: nn.Module) -> torch.Tensor:
        return torch.cat([parameter.detach().reshape(-1) for parameter in cls._parameters(network)])

    @classmethod
    def _load_parameter_vector(cls, network: nn.Module, vector: torch.Tensor) -> None:
        parameters = cls._parameters(network)
        expected = sum(parameter.numel() for parameter in parameters)
        if vector.ndim != 1 or vector.numel() != expected or not torch.isfinite(vector).all():
            raise ValueError("Parameter vector has an invalid shape or non-finite values")
        offset = 0
        with torch.no_grad():
            for parameter in parameters:
                next_offset = offset + parameter.numel()
                parameter.copy_(vector[offset:next_offset].view_as(parameter))
                offset = next_offset

    @classmethod
    def _residual_jacobian(
        cls,
        network: nn.Module,
        X: torch.Tensor,
        y: torch.Tensor,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized train residual and one resident dense Jacobian."""
        parameters = cls._parameters(network)
        predictions = network(X).reshape(-1)
        if predictions.shape != y.shape:
            raise ValueError("Network output shape must match training targets")
        if not torch.isfinite(predictions).all():
            raise ValueError("MLPLMTrainer produced non-finite training predictions")
        n = y.numel()
        residual = (predictions.detach() - y) / sqrt(n)
        jacobian = torch.empty(
            (n, sum(parameter.numel() for parameter in parameters)),
            dtype=torch.float64,
            device="cpu",
        )
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            basis = torch.zeros(
                (end - start, n), dtype=predictions.dtype, device=predictions.device
            )
            basis[torch.arange(end - start), torch.arange(start, end)] = 1.0
            gradients = torch.autograd.grad(
                predictions,
                parameters,
                grad_outputs=(basis,),
                is_grads_batched=True,
                retain_graph=end < n,
                allow_unused=True,
            )
            pieces = [
                torch.zeros(
                    (end - start, parameter.numel()),
                    dtype=parameter.dtype,
                    device=parameter.device,
                )
                if gradient is None
                else gradient.reshape(end - start, -1)
                for parameter, gradient in zip(parameters, gradients, strict=True)
            ]
            jacobian[start:end].copy_(torch.cat(pieces, dim=1) / sqrt(n))
        if not torch.isfinite(residual).all() or not torch.isfinite(jacobian).all():
            raise ValueError("MLPLMTrainer residual or Jacobian is non-finite")
        return residual, jacobian

    @staticmethod
    def _qr_step(
        residual: torch.Tensor, jacobian: torch.Tensor, damping: float
    ) -> torch.Tensor:
        """Solve [J; sqrt(lambda)I] delta ~= [-r; 0] using QR."""
        p = jacobian.shape[1]
        identity = torch.eye(p, dtype=jacobian.dtype, device=jacobian.device)
        augmented = torch.cat((jacobian, sqrt(damping) * identity), dim=0)
        rhs = torch.cat((-residual, torch.zeros(p, dtype=residual.dtype)))
        q, r = torch.linalg.qr(augmented, mode="reduced")
        delta = torch.linalg.solve_triangular(
            r, (q.mT @ rhs).unsqueeze(1), upper=True
        ).squeeze(1)
        if not torch.isfinite(delta).all():
            raise ValueError("LM QR solve produced a non-finite step")
        return delta

    def _next_damping(self, damping: float, *, accepted: bool) -> float:
        factor = self.damping_decrease if accepted else self.damping_increase
        lower = self.min_damping if accepted else damping
        upper = damping if accepted else self.max_damping
        return min(upper, max(lower, damping * factor))

    @staticmethod
    def _loss(network: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
        with torch.no_grad():
            predictions = network(X).reshape(-1)
            if predictions.shape != y.shape or not torch.isfinite(predictions).all():
                return float("inf")
            loss = torch.mean((predictions - y) ** 2)
        return float(loss.item()) if torch.isfinite(loss) else float("inf")

    @staticmethod
    def _array(values: np.ndarray, name: str, dimensions: int) -> np.ndarray:
        return TorchTrainer._validated_array(values, name, dimensions=dimensions)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        network_factory: Callable[[], nn.Module],
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
    ) -> nn.Module:
        if not callable(network_factory):
            raise TypeError("network_factory must be callable")
        X_values = self._array(X, "X", 2)
        y_values = self._array(y, "y", 1)
        if len(X_values) == 0 or X_values.shape[1] == 0 or len(y_values) == 0:
            raise ValueError("Training data must contain samples and features")
        if len(X_values) != len(y_values):
            raise ValueError("X and y must contain the same number of samples")
        if (X_validation is None) != (y_validation is None):
            raise ValueError("X_validation and y_validation must be provided together")
        if self.patience is not None and X_validation is None:
            raise ValueError("Validation data is required when patience is enabled")
        xv = yv = None
        if X_validation is not None and y_validation is not None:
            xv = self._array(X_validation, "X_validation", 2)
            yv = self._array(y_validation, "y_validation", 1)
            if len(xv) == 0 or len(yv) == 0 or len(xv) != len(yv):
                raise ValueError("Validation inputs and targets must be non-empty and aligned")
            if xv.shape[1:] != X_values.shape[1:]:
                raise ValueError("X_validation feature count must match training X")

        started = perf_counter()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            network = network_factory().to(device="cpu", dtype=torch.float64)
            self._parameters(network)
            X_tensor = torch.as_tensor(X_values, dtype=torch.float64)
            y_tensor = torch.as_tensor(y_values, dtype=torch.float64)
            Xv_tensor = None if xv is None else torch.as_tensor(xv, dtype=torch.float64)
            yv_tensor = None if yv is None else torch.as_tensor(yv, dtype=torch.float64)
            damping = self.initial_damping
            start_damping = damping
            current_vector = self._parameter_vector(network)
            current_loss = self._loss(network, X_tensor, y_tensor)
            if not isfinite(current_loss):
                raise ValueError("Initial LM training objective is non-finite")

            train_losses: list[float] = []
            validation_losses: list[float] = []
            best_state: dict[str, torch.Tensor] | None = None
            best_validation = float("inf")
            stopping_reference = float("inf")
            best_step: int | None = None
            no_improvement = 0
            accepted = rejected = iterations = 0
            stop_reason = "max_iterations"
            stopped_early = False

            for iteration in range(1, self.max_iterations + 1):
                iterations = iteration
                network.train()
                residual, jacobian = self._residual_jacobian(
                    network, X_tensor, y_tensor, self.jacobian_chunk_size
                )
                gradient_norm = float(torch.linalg.vector_norm(jacobian.mT @ residual).item())
                if not isfinite(gradient_norm):
                    raise ValueError("LM gradient is non-finite")
                if gradient_norm <= self.gradient_tolerance:
                    stop_reason = "gradient_tolerance"
                    break

                step_accepted = False
                for _ in range(self.max_damping_trials):
                    try:
                        delta = self._qr_step(residual, jacobian, damping)
                    except (RuntimeError, ValueError) as error:
                        if isinstance(error, ValueError) and "non-finite step" not in str(error):
                            raise
                        delta = None
                    if delta is not None:
                        candidate = current_vector + delta
                        try:
                            self._load_parameter_vector(network, candidate)
                            candidate_loss = self._loss(network, X_tensor, y_tensor)
                        except (RuntimeError, ValueError, FloatingPointError):
                            candidate_loss = float("inf")
                        if candidate_loss < current_loss:
                            current_vector = candidate.detach().clone()
                            current_loss = candidate_loss
                            damping = self._next_damping(damping, accepted=True)
                            accepted += 1
                            step_accepted = True
                            break
                    self._load_parameter_vector(network, current_vector)
                    rejected += 1
                    next_damping = self._next_damping(damping, accepted=False)
                    if next_damping == damping:
                        break
                    damping = next_damping

                if not step_accepted:
                    stop_reason = "damping_limit_or_rejected_trials"
                    if accepted == 0:
                        raise ValueError("MLPLMTrainer could not accept any finite improving LM step")
                    break

                train_losses.append(current_loss)
                if Xv_tensor is not None and yv_tensor is not None:
                    validation_loss = self._loss(network, Xv_tensor, yv_tensor)
                    if not isfinite(validation_loss):
                        raise ValueError("Validation loss is non-finite after an accepted LM step")
                    validation_losses.append(validation_loss)
                    if validation_loss < best_validation:
                        best_validation = validation_loss
                        best_step = accepted
                        best_state = {
                            name: tensor.detach().clone()
                            for name, tensor in network.state_dict().items()
                        }
                    if (
                        validation_loss < stopping_reference
                        and stopping_reference - validation_loss >= self.min_delta
                    ):
                        stopping_reference = validation_loss
                        no_improvement = 0
                    else:
                        no_improvement += 1
                    if self.patience is not None and no_improvement >= self.patience:
                        stop_reason = "validation_patience"
                        stopped_early = True
                        break

            restored = False
            if best_state is not None:
                network.load_state_dict(best_state)
                restored = True
            if not train_losses:
                raise ValueError(
                    "MLPLMTrainer completed without an accepted LM step; "
                    f"stopped because {stop_reason}"
                )
            network.eval()
            history = TrainingHistory(
                train_losses=tuple(train_losses),
                validation_losses=tuple(validation_losses),
                best_epoch=best_step,
                epochs_completed=len(train_losses),
                stopped_early=stopped_early,
                best_weights_restored=restored,
            )

        elapsed = perf_counter() - started
        # Commit trainer state only after the candidate completed successfully.
        self.history_ = history
        self.training_time_ = elapsed
        self.initial_damping_ = start_damping
        self.final_damping_ = damping
        self.accepted_steps_ = accepted
        self.rejected_steps_ = rejected
        self.iterations_ = iterations
        self.stop_reason_ = stop_reason
        self.best_validation_step_ = best_step
        return network
