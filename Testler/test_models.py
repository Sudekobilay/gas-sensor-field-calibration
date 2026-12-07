"""Unit tests for target-independent regression model contracts."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from Kaynak_Kodlar.models import MLP, BaseRegressor, LinearRegression
from Kaynak_Kodlar.training import TorchTrainer, TrainingHistory


def _linear_data(feature_count: int = 2) -> tuple[pd.DataFrame, pd.Series]:
    index = pd.Index([9, 4, 4, 2, 1, 8], name="row")
    values = np.arange(1, 6 * feature_count + 1, dtype=np.float64).reshape(
        6, feature_count
    )
    columns = [f"feature_{i}" for i in range(feature_count)]
    X = pd.DataFrame(values, columns=columns, index=index)
    coefficients = np.arange(1, feature_count + 1, dtype=np.float64)
    y = pd.Series(values @ coefficients + 2.5, index=index, name="target")
    return X, y


def _trainer(seed: int = 13) -> TorchTrainer:
    return TorchTrainer(
        optimizer="adam",
        learning_rate=0.01,
        epochs=25,
        batch_size=3,
        seed=seed,
    )


class _ConstantNetwork(nn.Module):
    """Small controlled network for deterministic trainer lifecycle tests."""

    def __init__(self) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.value.expand(len(values), 1)


class _DropoutNetwork(nn.Module):
    """Network that exposes its actual training-time dropout samples to tests."""

    def __init__(self) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=0.5)
        self.linear = nn.Linear(2, 1)
        self.training_dropout_outputs: list[torch.Tensor] = []

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        dropped = self.dropout(values)
        if self.training:
            self.training_dropout_outputs.append(dropped.detach().clone())
        return self.linear(dropped)


def _dropout_trainer(seed: int = 342) -> TorchTrainer:
    return TorchTrainer(
        optimizer="sgd",
        learning_rate=0.01,
        epochs=5,
        batch_size=None,
        seed=seed,
    )


def test_linear_regression_matches_hand_calculated_solution() -> None:
    X = pd.DataFrame(
        {"first": [0.0, 1.0, 2.0, 3.0], "second": [1.0, 0.0, 1.0, 2.0]},
        index=[4, 3, 3, 0],
    )
    y = pd.Series([1.0, 4.0, 5.0, 6.0], index=X.index)

    model = LinearRegression().fit(X, y)

    np.testing.assert_allclose(model.coef_, [2.0, -1.0], rtol=0, atol=1e-12)
    assert model.intercept_ == pytest.approx(2.0, abs=1e-12)
    np.testing.assert_allclose(model.predict(X), y.to_numpy(), rtol=0, atol=1e-12)
    assert model.feature_names_in_.tolist() == ["first", "second"]


def test_linear_regression_without_intercept() -> None:
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    y = pd.Series([2.0, 4.0, 6.0])

    model = LinearRegression(fit_intercept=False).fit(X, y)

    assert model.intercept_ == 0.0
    np.testing.assert_allclose(model.coef_, [2.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.predict(X), y.to_numpy(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("feature_count", [1, 3, 5])
def test_linear_regression_infers_feature_dimension(feature_count: int) -> None:
    X, y = _linear_data(feature_count)

    model = LinearRegression().fit(X, y)

    assert model.n_features_in_ == feature_count
    assert model.coef_.shape == (feature_count,)
    assert model.predict(X).shape == (len(X),)


def test_rank_deficient_design_uses_lstsq_minimum_norm_solution() -> None:
    values = np.arange(1.0, 7.0)
    X = pd.DataFrame({"left": values, "right": values})
    y = pd.Series(3.0 * values)

    model = LinearRegression(fit_intercept=False).fit(X, y)

    assert model.rank_ == 1
    np.testing.assert_allclose(model.coef_, [1.5, 1.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.predict(X), y.to_numpy(), rtol=0, atol=1e-12)


def test_linear_regression_uses_explicit_rcond_and_validates_it() -> None:
    X, y = _linear_data()
    model = LinearRegression(rcond=1e-12).fit(X, y)
    assert model.predict(X).shape == (len(X),)
    with pytest.raises(ValueError, match="rcond"):
        LinearRegression(rcond=-1.0)
    with pytest.raises(TypeError, match="rcond"):
        LinearRegression(rcond=True)  # type: ignore[arg-type]


def test_linear_regression_rejects_validation_without_changing_solution() -> None:
    X, y = _linear_data()
    model = LinearRegression().fit(X, y)
    expected = model.predict(X)

    with pytest.raises(ValueError, match="does not use validation"):
        LinearRegression().fit(
            X,
            y,
            X_validation=X.copy(),
            y_validation=y.copy(),
        )

    np.testing.assert_array_equal(model.predict(X), expected)


def test_mlp_infers_input_size_and_uses_configured_hidden_layers() -> None:
    X, y = _linear_data(feature_count=3)
    model = MLP(
        _trainer(),
        hidden_layers=(7, 4, 2),
        activation="tanh",
    ).fit(X, y)

    assert isinstance(model, BaseRegressor)
    assert model.n_features_in_ == 3
    assert model.network_[0].in_features == 3
    assert model.network_[0].out_features == 7
    assert model.network_[2].out_features == 4
    assert model.network_[4].out_features == 2
    assert model.network_[-1].out_features == 1
    predictions = model.predict(X)
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_mlp_training_is_reproducible_with_same_seed() -> None:
    X, y = _linear_data(feature_count=2)
    first = MLP(_trainer(seed=21), hidden_layers=(5, 3)).fit(X, y)
    second = MLP(_trainer(seed=21), hidden_layers=(5, 3)).fit(X, y)

    np.testing.assert_array_equal(first.predict(X), second.predict(X))


def test_mlp_requires_explicit_trainer_and_valid_architecture() -> None:
    with pytest.raises(TypeError, match="trainer interface"):
        MLP(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one layer"):
        MLP(_trainer(), hidden_layers=())
    with pytest.raises(ValueError, match="positive integers"):
        MLP(_trainer(), hidden_layers=(8, 0))
    with pytest.raises(ValueError, match="activation"):
        MLP(_trainer(), activation="linear")


def test_network_property_is_an_independent_inspectable_snapshot() -> None:
    X, y = _linear_data(feature_count=2)
    model = MLP(_trainer(), hidden_layers=(4,)).fit(X, y)
    expected = model.predict(X)
    exposed_network = model.network_

    with torch.no_grad():
        next(exposed_network.parameters()).add_(10.0)

    np.testing.assert_array_equal(model.predict(X), expected)
    assert exposed_network is not model._require_fitted()
    assert isinstance(exposed_network.state_dict(), dict)


def test_failed_mlp_refit_preserves_previous_network_and_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _linear_data(feature_count=2)
    model = MLP(_trainer(), hidden_layers=(4,)).fit(X, y)
    previous_network = model._require_fitted()
    previous_predictions = model.predict(X)

    def fail_fit(*args: object, **kwargs: object) -> nn.Module:
        raise ValueError("simulated trainer failure")

    monkeypatch.setattr(model.trainer, "fit", fail_fit)
    with pytest.raises(ValueError, match="simulated trainer failure"):
        model.fit(X, y)

    assert model._require_fitted() is previous_network
    np.testing.assert_array_equal(model.predict(X), previous_predictions)


def test_mlp_fitted_history_and_best_epoch_are_exposed_and_immutable() -> None:
    X, y = _linear_data(feature_count=2)
    X_validation = X.iloc[:2].copy()
    X_validation.index = [100, 101]
    y_validation = y.iloc[:2].copy()
    y_validation.index = X_validation.index
    model = MLP(
        _trainer(),
        hidden_layers=(4,),
    ).fit(
        X,
        y,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    history = model.history_
    assert isinstance(history, TrainingHistory)
    assert history.best_weights_restored is True
    assert len(history.train_losses) == history.epochs_completed == 25
    assert len(history.validation_losses) == history.epochs_completed
    assert model.best_epoch_ == history.best_epoch
    assert model.best_epoch_ is not None
    with pytest.raises((AttributeError, TypeError)):
        history.best_epoch = 0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        history.train_losses += (0.0,)  # type: ignore[misc]


def test_failed_mlp_refit_preserves_history_and_best_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _linear_data(feature_count=2)
    model = MLP(_trainer(), hidden_layers=(4,)).fit(
        X,
        y,
        X_validation=X.copy(),
        y_validation=y.copy(),
    )
    previous_state = model._require_fitted()
    previous_history = model.history_
    previous_best_epoch = model.best_epoch_
    previous_predictions = model.predict(X)

    def fail_fit(*args: object, **kwargs: object) -> nn.Module:
        raise ValueError("simulated validation refit failure")

    monkeypatch.setattr(model.trainer, "fit", fail_fit)
    with pytest.raises(ValueError, match="simulated validation refit failure"):
        model.fit(X, y, X_validation=X.copy(), y_validation=y.copy())

    assert model._require_fitted() is previous_state
    assert model.history_ is previous_history
    assert model.best_epoch_ == previous_best_epoch
    np.testing.assert_array_equal(model.predict(X), previous_predictions)


def test_failed_mid_training_refit_preserves_previous_mlp_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _linear_data(feature_count=2)
    X_validation = X.iloc[:2].copy()
    y_validation = y.iloc[:2].copy()
    model = MLP(_trainer(), hidden_layers=(4,)).fit(
        X,
        y,
        X_validation=X_validation,
        y_validation=y_validation,
    )
    previous_state = model._require_fitted()
    previous_predictions = model.predict(X)
    previous_history = model.history_
    previous_history_values = (
        previous_history.train_losses,
        previous_history.validation_losses,
        previous_history.epochs_completed,
        previous_history.best_weights_restored,
    )
    previous_best_epoch = model.best_epoch_
    previous_trainer_history = model.trainer.history_

    trainer = model.trainer
    original_evaluate_loss = trainer._evaluate_loss
    training_evaluations = 0
    validation_evaluations = 0

    def fail_on_third_validation_evaluation(
        network: nn.Module,
        values: torch.Tensor,
        targets: torch.Tensor,
        split_name: str,
    ) -> float:
        nonlocal training_evaluations, validation_evaluations
        if split_name == "Training":
            training_evaluations += 1
        elif split_name == "Validation":
            validation_evaluations += 1
            if validation_evaluations == 3:
                raise RuntimeError("controlled failure after three epochs")
        return original_evaluate_loss(network, values, targets, split_name)

    monkeypatch.setattr(
        trainer,
        "_evaluate_loss",
        fail_on_third_validation_evaluation,
    )

    with pytest.raises(RuntimeError, match="controlled failure after three epochs"):
        model.fit(
            X,
            y,
            X_validation=X_validation,
            y_validation=y_validation,
        )

    assert training_evaluations == validation_evaluations == 3
    assert model._require_fitted() is previous_state
    assert model.history_ is previous_history
    assert (
        model.history_.train_losses,
        model.history_.validation_losses,
        model.history_.epochs_completed,
        model.history_.best_weights_restored,
    ) == previous_history_values
    assert model.best_epoch_ == previous_best_epoch
    assert trainer.history_ is previous_trainer_history
    np.testing.assert_array_equal(model.predict(X), previous_predictions)


def test_invalid_validation_refit_preserves_previous_mlp_state() -> None:
    X, y = _linear_data(feature_count=2)
    model = MLP(_trainer(), hidden_layers=(4,)).fit(X, y)
    previous_state = model._require_fitted()
    previous_predictions = model.predict(X)

    with pytest.raises(ValueError, match="feature names and order"):
        model.fit(
            X,
            y,
            X_validation=X.iloc[:, ::-1],
            y_validation=y.copy(),
        )

    assert model._require_fitted() is previous_state
    np.testing.assert_array_equal(model.predict(X), previous_predictions)


def test_legacy_custom_trainer_without_history_still_fits_without_validation() -> None:
    class LegacyTrainer:
        def fit(self, X, y, *, network_factory):
            return network_factory()

    X, y = _linear_data(feature_count=2)
    model = MLP(LegacyTrainer(), hidden_layers=(3,)).fit(X, y)  # type: ignore[arg-type]

    assert model.predict(X).shape == (len(X),)
    assert model.history_ is None
    assert model.best_epoch_ is None


def test_custom_trainer_without_validation_support_is_rejected() -> None:
    class LegacyTrainer:
        def fit(self, X, y, *, network_factory):
            return network_factory()

    X, y = _linear_data(feature_count=2)
    model = MLP(LegacyTrainer(), hidden_layers=(3,))  # type: ignore[arg-type]
    before_state = model._fitted_state

    with pytest.raises(ValueError, match="does not support validation"):
        model.fit(
            X,
            y,
            X_validation=X.copy(),
            y_validation=y.copy(),
        )
    assert model._fitted_state is before_state


@pytest.mark.parametrize(
    ("X", "y", "error_type", "message"),
    [
        (np.ones((3, 1)), pd.Series([1.0, 2.0, 3.0]), TypeError, "DataFrame"),
        (pd.DataFrame({"x": [1.0, 2.0]}), [1.0, 2.0], TypeError, "Series"),
        (pd.DataFrame({"x": [1.0, 2.0]}), pd.Series([1.0]), ValueError, "same number"),
        (
            pd.DataFrame({"x": [1.0, 2.0]}, index=[1, 2]),
            pd.Series([1.0, 2.0], index=[2, 1]),
            ValueError,
            "indices",
        ),
        (pd.DataFrame({"x": [1.0, np.nan]}), pd.Series([1.0, 2.0]), ValueError, "NaN"),
        (
            pd.DataFrame({"x": [1.0, np.inf]}),
            pd.Series([1.0, 2.0]),
            ValueError,
            "infinite",
        ),
        (
            pd.DataFrame({"x": [True, False]}),
            pd.Series([1.0, 2.0]),
            TypeError,
            "boolean",
        ),
        (pd.DataFrame({"x": ["1", "2"]}), pd.Series([1.0, 2.0]), TypeError, "numeric"),
        (pd.DataFrame({"x": [1.0, 2.0]}), pd.Series([1.0, np.nan]), ValueError, "NaN"),
        (
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([1.0, np.inf]),
            ValueError,
            "infinite",
        ),
        (
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([True, False]),
            TypeError,
            "boolean",
        ),
        (
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([1.0 + 2.0j, 2.0 + 0.0j]),
            TypeError,
            "real numeric",
        ),
    ],
)
def test_fit_rejects_invalid_or_misaligned_inputs(
    X: object,
    y: object,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        LinearRegression().fit(X, y)  # type: ignore[arg-type]


def test_predict_rejects_schema_order_and_fit_before_predict() -> None:
    X, y = _linear_data()
    model = LinearRegression()
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(X)
    model.fit(X, y)

    with pytest.raises(ValueError, match="column order"):
        model.predict(X.iloc[:, ::-1])
    with pytest.raises(ValueError, match="missing columns"):
        model.predict(X.drop(columns=["feature_0"]))


def test_fit_rejects_duplicate_feature_columns() -> None:
    X = pd.DataFrame([[1.0, 2.0], [2.0, 4.0]], columns=["x", "x"])
    y = pd.Series([1.0, 2.0])

    with pytest.raises(ValueError, match="duplicate column names"):
        LinearRegression().fit(X, y)


def test_fit_validation_pair_must_be_complete() -> None:
    X, y = _linear_data()
    with pytest.raises(ValueError, match="provided together"):
        LinearRegression().fit(X, y, X_validation=X.copy())
    with pytest.raises(ValueError, match="provided together"):
        LinearRegression().fit(X, y, y_validation=y.copy())


def test_validation_indices_need_only_align_with_each_other() -> None:
    X, y = _linear_data()
    X_validation = X.iloc[:3].copy()
    X_validation.index = [101, 102, 103]
    y_validation = y.iloc[:3].copy()
    y_validation.index = X_validation.index

    model = MLP(_trainer(), hidden_layers=(4,)).fit(
        X,
        y,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    assert len(model.history_.validation_losses) == model.history_.epochs_completed


def test_validation_feature_order_must_match_training_schema() -> None:
    X = pd.DataFrame({"first": [1.0, 2.0], "second": [2.0, 3.0]})
    y = pd.Series([1.0, 2.0])
    X_validation = X.iloc[:, ::-1].copy()

    with pytest.raises(ValueError, match="feature names and order"):
        LinearRegression().fit(
            X,
            y,
            X_validation=X_validation,
            y_validation=y.copy(),
        )


@pytest.mark.parametrize(
    "X_validation,y_validation,error_type,message",
    [
        (
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([1.0]),
            ValueError,
            "same number of rows",
        ),
        (
            pd.DataFrame({"x": [1.0, 2.0]}, index=[4, 5]),
            pd.Series([1.0, 2.0], index=[5, 4]),
            ValueError,
            "indices must match",
        ),
        (
            pd.DataFrame({"other": [1.0, 2.0]}),
            pd.Series([1.0, 2.0]),
            ValueError,
            "feature names and order",
        ),
        (
            pd.DataFrame({"x": [1.0, np.nan]}),
            pd.Series([1.0, 2.0]),
            ValueError,
            "NaN",
        ),
        (
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([1.0, np.inf]),
            ValueError,
            "infinite",
        ),
        (
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([True, False]),
            TypeError,
            "boolean",
        ),
        (
            pd.DataFrame({"x": [1.0, 2.0]}),
            pd.Series([1.0 + 2.0j, 2.0 + 0.0j]),
            TypeError,
            "real numeric",
        ),
        (
            pd.DataFrame({"x": [1.0, np.inf]}),
            pd.Series([1.0, 2.0]),
            ValueError,
            "infinite",
        ),
        (
            pd.DataFrame({"x": pd.Series([True, False], dtype=bool)}),
            pd.Series([1.0, 2.0]),
            TypeError,
            "boolean",
        ),
        (
            pd.DataFrame({"x": pd.Series([1.0 + 1.0j, 2.0 + 0.0j])}),
            pd.Series([1.0, 2.0]),
            TypeError,
            "real numeric",
        ),
    ],
)
def test_validation_data_is_checked_like_training_data(
    X_validation: object,
    y_validation: object,
    error_type: type[Exception],
    message: str,
) -> None:
    X = pd.DataFrame({"x": [1.0, 2.0]})
    y = pd.Series([1.0, 2.0])
    with pytest.raises(error_type, match=message):
        LinearRegression().fit(
            X,
            y,
            X_validation=X_validation,  # type: ignore[arg-type]
            y_validation=y_validation,  # type: ignore[arg-type]
        )


def test_torch_trainer_records_losses_without_validation_gradient_or_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TrackingNetwork(_ConstantNetwork):
        def __init__(self) -> None:
            super().__init__()
            self.forward_modes: list[tuple[float, bool]] = []

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            self.forward_modes.append(
                (float(values[0, 0]), torch.is_grad_enabled())
            )
            return super().forward(values)

    original_sgd = torch.optim.SGD
    optimizer_instances = []

    class CountingSGD(original_sgd):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            self.step_count = 0
            optimizer_instances.append(self)

        def step(self, closure=None):
            self.step_count += 1
            return super().step(closure)

    monkeypatch.setattr(torch.optim, "SGD", CountingSGD)
    trainer = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.1,
        epochs=3,
        batch_size=2,
        seed=5,
    )
    networks: list[TrackingNetwork] = []

    def factory() -> TrackingNetwork:
        network = TrackingNetwork()
        networks.append(network)
        return network

    X_train = np.ones((4, 1), dtype=np.float64)
    y_train = np.ones(4, dtype=np.float64)
    X_validation = np.full((2, 1), 2.0, dtype=np.float64)
    y_validation = -np.ones(2, dtype=np.float64)
    trainer.fit(
        X_train,
        y_train,
        network_factory=factory,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    history = trainer.history_
    assert isinstance(history, TrainingHistory)
    assert len(history.train_losses) == len(history.validation_losses) == 3
    assert history.epochs_completed == 3
    assert history.best_epoch is not None
    assert all(np.isfinite(history.train_losses))
    assert all(np.isfinite(history.validation_losses))
    network = networks[0]
    validation_modes = [mode for marker, mode in network.forward_modes if marker == 2.0]
    training_modes = [mode for marker, mode in network.forward_modes if marker == 1.0]
    assert validation_modes == [False, False, False]
    assert any(training_modes)
    assert optimizer_instances[0].step_count == 3 * 2


def test_torch_trainer_early_stopping_and_best_weights_are_deterministic() -> None:
    trainer = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.1,
        epochs=10,
        batch_size=None,
        seed=1,
        patience=2,
        min_delta=0.0,
    )
    X_train = np.ones((2, 1), dtype=np.float64)
    y_train = np.ones(2, dtype=np.float64)
    X_validation = np.full((2, 1), 2.0, dtype=np.float64)
    y_validation = -np.ones(2, dtype=np.float64)

    network = trainer.fit(
        X_train,
        y_train,
        network_factory=_ConstantNetwork,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    history = trainer.history_
    assert history is not None
    assert history.stopped_early is True
    assert history.epochs_completed == 3
    assert history.best_epoch == 1
    assert len(history.train_losses) == len(history.validation_losses) == 3
    assert float(network.value.detach().item()) == pytest.approx(0.2)


def test_min_delta_controls_stopping_not_best_epoch_selection() -> None:
    X_train = np.ones((2, 1), dtype=np.float64)
    y_train = np.ones(2, dtype=np.float64)
    X_validation = np.full((2, 1), 2.0, dtype=np.float64)
    y_validation = np.ones(2, dtype=np.float64)

    with_delta = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.1,
        epochs=6,
        seed=1,
        patience=2,
        min_delta=0.5,
    )
    without_delta = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.1,
        epochs=6,
        seed=1,
        patience=2,
        min_delta=0.0,
    )
    with_delta.fit(
        X_train,
        y_train,
        network_factory=_ConstantNetwork,
        X_validation=X_validation,
        y_validation=y_validation,
    )
    without_delta.fit(
        X_train,
        y_train,
        network_factory=_ConstantNetwork,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    assert with_delta.history_.stopped_early is True
    assert with_delta.history_.epochs_completed == 3
    assert with_delta.history_.best_epoch == 3
    assert without_delta.history_.stopped_early is False
    assert without_delta.history_.epochs_completed == 6
    assert without_delta.history_.best_epoch == 6


def test_min_delta_improvement_equal_to_threshold_resets_patience() -> None:
    trainer = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.25,
        epochs=8,
        batch_size=None,
        seed=1,
        patience=1,
        min_delta=0.1875,
    )
    X_train = np.ones((2, 1), dtype=np.float64)
    y_train = np.ones(2, dtype=np.float64)
    X_validation = np.full((2, 1), 2.0, dtype=np.float64)
    y_validation = np.ones(2, dtype=np.float64)

    trainer.fit(
        X_train,
        y_train,
        network_factory=_ConstantNetwork,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    assert trainer.history_.stopped_early is True
    assert trainer.history_.epochs_completed == 3
    assert trainer.history_.best_epoch == 3


def test_torch_trainer_without_validation_keeps_fixed_epoch_behavior() -> None:
    trainer = _trainer()
    X, y = _linear_data(feature_count=2)
    trainer.fit(
        X.to_numpy(dtype=np.float64),
        y.to_numpy(dtype=np.float64),
        network_factory=lambda: nn.Linear(2, 1, dtype=torch.float64),
    )

    history = trainer.history_
    assert history is not None
    assert len(history.train_losses) == 25
    assert history.validation_losses == ()
    assert history.best_epoch is None
    assert history.stopped_early is False
    assert history.epochs_completed == 25


def test_torch_trainer_history_changes_only_after_successful_fit() -> None:
    class InvalidValidationOutput(_ConstantNetwork):
        def forward(self, values: torch.Tensor) -> torch.Tensor:
            output = super().forward(values)
            if float(values[0, 0]) == 2.0:
                return output.reshape(-1)
            return output

    trainer = _trainer()
    X_train = np.ones((4, 1), dtype=np.float64)
    y_train = np.ones(4, dtype=np.float64)
    trainer.fit(X_train, y_train, network_factory=_ConstantNetwork)
    previous_history = trainer.history_

    with pytest.raises(ValueError, match="Validation target tensor shape"):
        trainer.fit(
            X_train,
            y_train,
            network_factory=InvalidValidationOutput,
            X_validation=np.full((2, 1), 2.0, dtype=np.float64),
            y_validation=np.ones(2, dtype=np.float64),
        )

    assert trainer.history_ is previous_history


def test_torch_trainer_records_full_epoch_train_losses() -> None:
    trainer = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.1,
        epochs=3,
        batch_size=None,
        seed=1,
    )
    X = np.ones((2, 1), dtype=np.float64)
    y = np.ones(2, dtype=np.float64)

    trainer.fit(X, y, network_factory=_ConstantNetwork)

    assert trainer.history_.train_losses == pytest.approx(
        (0.64, 0.4096, 0.262144),
        rel=1e-12,
        abs=1e-12,
    )


def test_patience_none_disables_early_stopping_even_with_validation() -> None:
    trainer = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.1,
        epochs=5,
        batch_size=None,
        seed=1,
        patience=None,
    )
    X_train = np.ones((2, 1), dtype=np.float64)
    y_train = np.ones(2, dtype=np.float64)
    X_validation = np.full((2, 1), 2.0, dtype=np.float64)
    y_validation = -np.ones(2, dtype=np.float64)

    trainer.fit(
        X_train,
        y_train,
        network_factory=_ConstantNetwork,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    assert trainer.history_.epochs_completed == 5
    assert trainer.history_.stopped_early is False


def test_torch_trainer_requires_validation_for_enabled_patience() -> None:
    trainer = TorchTrainer(
        optimizer="adam",
        learning_rate=0.01,
        epochs=2,
        seed=1,
        patience=1,
    )
    X = np.ones((2, 1), dtype=np.float64)
    y = np.ones(2, dtype=np.float64)
    with pytest.raises(ValueError, match="Validation data is required"):
        trainer.fit(X, y, network_factory=_ConstantNetwork)


@pytest.mark.parametrize("patience", [0, -1])
def test_torch_trainer_rejects_non_positive_patience(patience: int) -> None:
    with pytest.raises(ValueError, match="patience"):
        TorchTrainer(
            optimizer="adam",
            learning_rate=0.01,
            epochs=2,
            seed=1,
            patience=patience,
        )


@pytest.mark.parametrize("patience", [True, 1.5])
def test_torch_trainer_rejects_invalid_patience_type(patience: object) -> None:
    with pytest.raises(TypeError, match="patience"):
        TorchTrainer(
            optimizer="adam",
            learning_rate=0.01,
            epochs=2,
            seed=1,
            patience=patience,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("min_delta", [-0.1, np.nan, np.inf])
def test_torch_trainer_rejects_invalid_min_delta_values(
    min_delta: float,
) -> None:
    with pytest.raises(ValueError, match="min_delta"):
        TorchTrainer(
            optimizer="adam",
            learning_rate=0.01,
            epochs=2,
            seed=1,
            min_delta=min_delta,
        )


@pytest.mark.parametrize("min_delta", [True, 1.0 + 0.0j, "0.1"])
def test_torch_trainer_rejects_invalid_min_delta_types(
    min_delta: object,
) -> None:
    with pytest.raises(TypeError, match="min_delta"):
        TorchTrainer(
            optimizer="adam",
            learning_rate=0.01,
            epochs=2,
            seed=1,
            min_delta=min_delta,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "invalid_value,error_type,message",
    [
        (np.nan, ValueError, "NaN"),
        (np.inf, ValueError, "infinite"),
        (True, TypeError, "boolean"),
        (1.0 + 1.0j, TypeError, "real numeric"),
    ],
    ids=["nan", "infinity", "boolean", "complex"],
)
def test_predict_rejects_invalid_values(
    invalid_value: object,
    error_type: type[Exception],
    message: str,
) -> None:
    X, y = _linear_data(feature_count=1)
    model = LinearRegression().fit(X, y)
    if isinstance(invalid_value, (bool, complex)):
        if isinstance(invalid_value, bool):
            invalid_values = pd.Series(True, index=X.index, dtype=bool)
        else:
            invalid_values = X.iloc[:, 0].astype(np.complex128)
            invalid_values.iloc[0] = invalid_value
        invalid_X = pd.DataFrame({"feature_0": invalid_values}, index=X.index)
    else:
        invalid_X = X.copy()
        invalid_X.iloc[0, 0] = invalid_value

    with pytest.raises(error_type, match=message):
        model.predict(invalid_X)


def test_torch_trainer_rejects_prediction_target_shape_mismatch() -> None:
    class VectorOutputNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.offset = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            return values[:, 0] + self.offset

    trainer = _trainer()
    X = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    with pytest.raises(ValueError, match=r"prediction shape \(3,\).*target tensor shape \(3, 1\)"):
        trainer.fit(X, y, network_factory=VectorOutputNetwork)


def test_failed_refit_preserves_previous_linear_model() -> None:
    X, y = _linear_data()
    model = LinearRegression().fit(X, y)
    before = model.predict(X)

    with pytest.raises(ValueError, match="indices"):
        model.fit(X, y.iloc[::-1])

    np.testing.assert_array_equal(model.predict(X), before)


@pytest.mark.parametrize(
    "loss,error_type",
    [
        (np.nan, ValueError),
        (np.inf, ValueError),
        (-0.1, ValueError),
        (True, TypeError),
    ],
    ids=["nan", "infinity", "negative", "boolean"],
)
def test_training_history_rejects_invalid_loss_values(
    loss: object,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        TrainingHistory(
            train_losses=(loss,),  # type: ignore[arg-type]
            validation_losses=(),
            best_epoch=None,
            epochs_completed=1,
            stopped_early=False,
        )


@pytest.mark.parametrize(
    "field,value,error_type",
    [
        ("best_epoch", True, TypeError),
        ("epochs_completed", True, TypeError),
        ("stopped_early", 1, TypeError),
    ],
)
def test_training_history_rejects_boolean_or_non_boolean_state(
    field: str,
    value: object,
    error_type: type[Exception],
) -> None:
    arguments: dict[str, object] = {
        "train_losses": (0.5,),
        "validation_losses": (0.4,),
        "best_epoch": 1,
        "epochs_completed": 1,
        "stopped_early": False,
    }
    arguments[field] = value

    with pytest.raises(error_type):
        TrainingHistory(**arguments)  # type: ignore[arg-type]


def test_training_history_accepts_valid_values_with_and_without_validation() -> None:
    without_validation = TrainingHistory(
        train_losses=(0.5, 0.25),
        validation_losses=(),
        best_epoch=None,
        epochs_completed=2,
        stopped_early=False,
    )
    with_validation = TrainingHistory(
        train_losses=(0.5, 0.25),
        validation_losses=(0.6, 0.3),
        best_epoch=2,
        epochs_completed=2,
        stopped_early=False,
    )

    assert without_validation.train_losses == (0.5, 0.25)
    assert with_validation.best_epoch == 2


@pytest.mark.parametrize(
    "X,y,error_type,message",
    [
        (np.ones(2), np.ones(2), ValueError, "X must be 2-dimensional"),
        (np.ones((2, 1)), np.ones((2, 1)), ValueError, "y must be 1-dimensional"),
        (np.empty((0, 1)), np.empty(0), ValueError, "at least one training example"),
        (np.ones((2, 1)), np.ones(1), ValueError, "same number of samples"),
        (np.ones((2, 1), dtype=bool), np.ones(2), TypeError, "boolean"),
        (np.ones((2, 1), dtype=complex), np.ones(2), TypeError, "real numeric"),
        (np.array([[np.nan], [1.0]]), np.ones(2), ValueError, "finite"),
        (np.array([[np.inf], [1.0]]), np.ones(2), ValueError, "finite"),
        (np.ones((2, 1)), np.array([True, False]), TypeError, "boolean"),
        (
            np.ones((2, 1)),
            np.array([1.0 + 0.0j, 2.0 + 0.0j]),
            TypeError,
            "real numeric",
        ),
        (np.ones((2, 1)), np.array([np.nan, 1.0]), ValueError, "finite"),
    ],
    ids=[
        "x-dimension",
        "y-dimension",
        "empty-training",
        "row-count",
        "boolean-x",
        "complex-x",
        "nan-x",
        "infinite-x",
        "boolean-y",
        "complex-y",
        "nan-y",
    ],
)
def test_torch_trainer_validates_direct_training_arrays(
    X: np.ndarray,
    y: np.ndarray,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        _trainer().fit(X, y, network_factory=_ConstantNetwork)


@pytest.mark.parametrize(
    "X_validation,y_validation,message",
    [
        (np.ones((2, 1)), None, "provided together"),
        (None, np.ones(2), "provided together"),
        (np.ones((0, 1)), np.empty(0), "at least one example"),
        (np.ones((2, 2)), np.ones(2), "feature count"),
        (np.ones((2, 1)), np.ones(1), "same number of samples"),
        (np.ones((2, 1), dtype=bool), np.ones(2), "boolean"),
        (np.ones((2, 1)), np.array([1.0, np.inf]), "finite"),
    ],
)
def test_torch_trainer_validates_direct_validation_arrays(
    X_validation: np.ndarray | None,
    y_validation: np.ndarray | None,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        _trainer().fit(
            np.ones((2, 1)),
            np.ones(2),
            network_factory=_ConstantNetwork,
            X_validation=X_validation,
            y_validation=y_validation,
        )


def test_torch_trainer_fit_preserves_global_cpu_rng_state() -> None:
    torch.manual_seed(4301)
    rng_before = torch.random.get_rng_state().clone()
    _trainer().fit(
        np.arange(8, dtype=np.float64).reshape(4, 2),
        np.arange(4, dtype=np.float64),
        network_factory=lambda: nn.Sequential(
            nn.Linear(2, 3),
            nn.Tanh(),
            nn.Linear(3, 1),
        ),
    )

    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_torch_trainer_same_seed_and_data_are_reproducible() -> None:
    X = np.arange(12, dtype=np.float64).reshape(6, 2)
    y = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=np.float64)

    def network_factory() -> nn.Module:
        return nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))

    first = _trainer(seed=710).fit(X, y, network_factory=network_factory)
    second = _trainer(seed=710).fit(X, y, network_factory=network_factory)

    for first_value, second_value in zip(
        first.state_dict().values(), second.state_dict().values()
    ):
        torch.testing.assert_close(first_value, second_value, rtol=0, atol=0)


def test_dropout_training_preserves_global_rng_and_uses_training_randomness() -> None:
    torch.manual_seed(4301)
    rng_before = torch.random.get_rng_state().clone()
    network = _dropout_trainer().fit(
        np.ones((64, 2), dtype=np.float64),
        np.ones(64, dtype=np.float64),
        network_factory=_DropoutNetwork,
    )

    assert isinstance(network, _DropoutNetwork)
    assert len(network.training_dropout_outputs) == 5
    assert any(
        not torch.equal(sample, torch.ones_like(sample))
        for sample in network.training_dropout_outputs
    )
    assert any(
        not torch.equal(first, second)
        for first, second in zip(
            network.training_dropout_outputs,
            network.training_dropout_outputs[1:],
        )
    )
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_dropout_training_with_same_seed_and_data_is_reproducible() -> None:
    X = np.ones((64, 2), dtype=np.float64)
    y = np.linspace(0.0, 1.0, len(X), dtype=np.float64)

    first = _dropout_trainer().fit(X, y, network_factory=_DropoutNetwork)
    second = _dropout_trainer().fit(X, y, network_factory=_DropoutNetwork)

    assert isinstance(first, _DropoutNetwork)
    assert isinstance(second, _DropoutNetwork)
    for first_value, second_value in zip(
        first.state_dict().values(), second.state_dict().values()
    ):
        torch.testing.assert_close(first_value, second_value, rtol=0, atol=0)
    assert len(first.training_dropout_outputs) == len(second.training_dropout_outputs)
    for first_sample, second_sample in zip(
        first.training_dropout_outputs,
        second.training_dropout_outputs,
    ):
        torch.testing.assert_close(first_sample, second_sample, rtol=0, atol=0)
