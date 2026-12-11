"""Focused tests for the separate MLP Levenberg-Marquardt trainer."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from Kaynak_Kodlar.evaluation import _model_configuration
from Kaynak_Kodlar.models import MLP
from Kaynak_Kodlar.training import MLPLMTrainer


def _network() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2, 2, dtype=torch.float64),
        nn.ReLU(),
        nn.Linear(2, 1, dtype=torch.float64),
    )


def _trainer(**overrides: object) -> MLPLMTrainer:
    settings: dict[str, object] = {
        "seed": 41,
        "max_iterations": 8,
        "initial_damping": 0.01,
        "patience": None,
    }
    settings.update(overrides)
    return MLPLMTrainer(**settings)  # type: ignore[arg-type]


def _arrays() -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[-1.0, 0.2], [-0.5, 1.0], [0.3, -0.7], [0.8, 0.6]], dtype=np.float64)
    y = np.array([-0.8, -0.1, 0.7, 1.4], dtype=np.float64)
    return X, y


def test_parameter_vector_round_trip_includes_each_linear_bias() -> None:
    network = _network()
    with torch.no_grad():
        for position, parameter in enumerate(network.parameters()):
            parameter.copy_(torch.arange(parameter.numel()).reshape(parameter.shape) + position)
    expected = [parameter.detach().clone() for parameter in network.parameters()]
    vector = MLPLMTrainer._parameter_vector(network)

    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
    MLPLMTrainer._load_parameter_vector(network, vector)

    assert vector.numel() == sum(parameter.numel() for parameter in network.parameters())
    assert vector.numel() == sum(layer.weight.numel() + layer.bias.numel() for layer in network if isinstance(layer, nn.Linear))
    for actual, wanted in zip(network.parameters(), expected, strict=True):
        torch.testing.assert_close(actual, wanted)


def test_jacobian_shape_finiteness_and_finite_difference() -> None:
    torch.manual_seed(5)
    network = _network()
    X = torch.tensor([[-0.7, 0.2], [0.4, -0.9]], dtype=torch.float64)
    y = torch.tensor([0.3, -0.2], dtype=torch.float64)
    residual, jacobian = MLPLMTrainer._residual_jacobian(
        network, X, y, chunk_size=1
    )
    vector = MLPLMTrainer._parameter_vector(network)
    eps = 1e-6
    column = 2
    plus, minus = vector.clone(), vector.clone()
    plus[column] += eps
    minus[column] -= eps
    MLPLMTrainer._load_parameter_vector(network, plus)
    r_plus = (network(X).reshape(-1) - y) / np.sqrt(len(y))
    MLPLMTrainer._load_parameter_vector(network, minus)
    r_minus = (network(X).reshape(-1) - y) / np.sqrt(len(y))

    assert residual.shape == (2,)
    assert jacobian.shape == (2, vector.numel())
    assert torch.isfinite(residual).all() and torch.isfinite(jacobian).all()
    finite_difference = (r_plus - r_minus) / (2 * eps)
    torch.testing.assert_close(jacobian[:, column], finite_difference, rtol=2e-5, atol=2e-7)


def test_accepted_step_reduces_training_objective() -> None:
    X, y = _arrays()
    torch.manual_seed(41)
    initial = _network()
    y_tensor = torch.as_tensor(y, dtype=torch.float64)
    initial_loss = float(torch.mean((_network_output(initial, X) - y_tensor) ** 2))
    trainer = _trainer(max_iterations=1)
    fitted = trainer.fit(X, y, network_factory=_network)
    final_loss = float(torch.mean((_network_output(fitted, X) - y_tensor) ** 2))

    assert trainer.accepted_steps_ == 1
    assert final_loss < initial_loss
    assert trainer.history_ is not None
    assert trainer.history_.train_losses[-1] == pytest.approx(final_loss)


def _network_output(network: nn.Module, X: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        return network(torch.as_tensor(X, dtype=torch.float64)).reshape(-1)


def test_damping_decreases_after_acceptance_and_increases_after_rejection() -> None:
    trainer = _trainer(initial_damping=0.1)
    assert trainer._next_damping(0.1, accepted=True) == pytest.approx(0.03)
    assert trainer._next_damping(0.1, accepted=False) == pytest.approx(1.0)
    assert trainer._next_damping(trainer.max_damping, accepted=False) == trainer.max_damping


def test_rejected_trial_increases_damping_before_accepted_retry(monkeypatch) -> None:
    X, y = _arrays()
    trainer = _trainer(max_iterations=1, max_damping_trials=3)
    original_qr_step = trainer._qr_step
    calls = 0

    def reject_once_then_solve(residual, jacobian, damping):
        nonlocal calls
        calls += 1
        if calls == 1:
            return torch.full(
                (jacobian.shape[1],), 1000.0, dtype=torch.float64
            )
        return original_qr_step(residual, jacobian, damping)

    monkeypatch.setattr(trainer, "_qr_step", reject_once_then_solve)
    trainer.fit(X, y, network_factory=_network)

    assert trainer.rejected_steps_ == 1
    assert trainer.accepted_steps_ == 1
    assert trainer.final_damping_ == pytest.approx(0.03)


def test_validation_values_do_not_enter_training_weight_update() -> None:
    X, y = _arrays()
    validation_X = X[::-1].copy()
    validation_y_a = np.full(len(X), -50.0)
    validation_y_b = np.full(len(X), 75.0)
    first = _trainer(max_iterations=1)
    second = _trainer(max_iterations=1)
    network_a = first.fit(
        X, y, network_factory=_network,
        X_validation=validation_X, y_validation=validation_y_a,
    )
    network_b = second.fit(
        X, y, network_factory=_network,
        X_validation=validation_X, y_validation=validation_y_b,
    )
    for parameter_a, parameter_b in zip(network_a.parameters(), network_b.parameters(), strict=True):
        torch.testing.assert_close(parameter_a, parameter_b)


def test_validation_early_stopping_restores_best_accepted_step() -> None:
    X = np.linspace(-1.0, 1.0, 8, dtype=np.float64).reshape(-1, 1)
    y = 2.0 * X[:, 0]
    validation_y = -2.0 * X[:, 0]
    trainer = MLPLMTrainer(
        seed=5,
        max_iterations=20,
        initial_damping=1e-3,
        patience=1,
    )
    model = MLP(trainer, hidden_layers=(3,), activation="relu")
    frame = pd.DataFrame(X, columns=["sensor"])
    target = pd.Series(y, index=frame.index)
    validation_target = pd.Series(validation_y, index=frame.index)
    model.fit(
        frame,
        target,
        X_validation=frame.copy(),
        y_validation=validation_target,
    )
    history = model.history_
    assert history is not None
    assert history.validation_losses
    assert history.best_weights_restored is True
    assert history.stopped_early is True
    restored_loss = float(np.mean((model.predict(frame) - validation_y) ** 2))
    assert restored_loss == pytest.approx(min(history.validation_losses), rel=1e-9, abs=1e-10)
    if history.stopped_early:
        assert trainer.stop_reason_ == "validation_patience"
    assert trainer.best_validation_step_ == history.best_epoch


def test_same_seed_is_reproducible() -> None:
    X, y = _arrays()
    first = _trainer(max_iterations=3).fit(X, y, network_factory=_network)
    second = _trainer(max_iterations=3).fit(X, y, network_factory=_network)
    for parameter_a, parameter_b in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(parameter_a, parameter_b, rtol=0, atol=0)


def test_failed_refit_preserves_previously_fitted_mlp() -> None:
    X, y = _arrays()
    trainer = _trainer(max_iterations=2)
    model = MLP(trainer, hidden_layers=(3,))
    frame = pd.DataFrame(X, columns=["a", "b"])
    target = pd.Series(y, index=frame.index)
    model.fit(frame, target)
    before = model.predict(frame)
    invalid = frame.copy()
    invalid.iloc[0, 0] = np.nan

    with pytest.raises(ValueError, match="NaN or infinite"):
        model.fit(invalid, target)
    np.testing.assert_array_equal(model.predict(frame), before)


def test_evaluation_configuration_records_lm_telemetry() -> None:
    X, y = _arrays()
    trainer = _trainer(max_iterations=2)
    model = MLP(trainer, hidden_layers=(3,))
    frame = pd.DataFrame(X, columns=["a", "b"])
    model.fit(frame, pd.Series(y, index=frame.index))
    configuration, history = _model_configuration(model, None)

    assert configuration["trainer_class"] == "MLPLMTrainer"
    assert configuration["training_time"] == trainer.training_time_
    assert configuration["lm"]["accepted_steps_"] == trainer.accepted_steps_
    assert configuration["lm"]["final_damping_"] == trainer.final_damping_
    assert configuration["lm"]["stop_reason_"] == trainer.stop_reason_
    assert history is trainer.history_
