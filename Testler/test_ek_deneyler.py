"""Tests for the supplementary experiment helpers and the RPROP trainer option."""

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar.ek_deneyler import TargetScaled, paper_mlp, score
from Kaynak_Kodlar.models import LinearRegression
from Kaynak_Kodlar.training import TorchTrainer


def _data(n: int = 120, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = pd.Series(10 + 3 * X["a"] - 2 * X["b"] + rng.normal(scale=0.1, size=n))
    return X, y


def test_rprop_is_an_accepted_optimizer() -> None:
    trainer = TorchTrainer(optimizer="rprop", learning_rate=0.01, epochs=5, seed=0)
    assert trainer.optimizer == "rprop"
    with pytest.raises(ValueError):
        TorchTrainer(optimizer="lbfgs", learning_rate=0.01, epochs=5, seed=0)


def test_target_scaled_linear_regression_matches_unscaled_fit() -> None:
    X, y = _data()
    plain = LinearRegression().fit(X, y).predict(X)
    wrapped = TargetScaled(LinearRegression(), clip_at_zero=False).fit(X, y).predict(X)
    np.testing.assert_allclose(wrapped, plain, rtol=1e-9, atol=1e-9)


def test_clipping_removes_negative_concentrations() -> None:
    X, y = _data()
    model = TargetScaled(LinearRegression(), scale_target=False).fit(X, y - 10)
    assert (model.predict(X) >= 0).all()


def test_paper_mlp_learns_a_linear_relation() -> None:
    X, y = _data(n=200)
    model = paper_mlp(seed=0)
    model.fit(X.iloc[:150], y.iloc[:150], X_validation=X.iloc[150:],
              y_validation=y.iloc[150:])
    assert model.hidden_layers == (5,)
    assert model.activation == "tanh"
    assert score(y.to_numpy(), model.predict(X))["r2"] > 0.9


def test_score_reports_negative_prediction_share() -> None:
    result = score(np.array([1.0, 2.0, 3.0, 4.0]), np.array([-1.0, 2.0, 3.0, 5.0]))
    assert result["negative_prediction_share"] == pytest.approx(0.25)
    assert {"mae", "rmse", "r2", "bias", "spearman", "mre", "mape"} <= result.keys()
