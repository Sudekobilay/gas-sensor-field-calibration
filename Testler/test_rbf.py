"""Focused tests for the pointwise Gaussian RBF regression baseline."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans as SklearnKMeans

from Kaynak_Kodlar import pipeline
from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.evaluation import evaluate_model
from Kaynak_Kodlar.models import BaseRegressor, RBFRegressor
from Kaynak_Kodlar.models import rbf as rbf_module
from Kaynak_Kodlar.training import LeastSquaresTrainer

FEATURES = (
    "PT08.S1(CO)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
)


def _data(
    *,
    train_count: int = 40,
    validation_count: int = 10,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    generator = np.random.default_rng(321)
    train_values = generator.normal(size=(train_count, len(FEATURES)))
    validation_values = generator.normal(
        loc=0.2,
        size=(validation_count, len(FEATURES)),
    )
    train_X = pd.DataFrame(train_values, columns=FEATURES)
    validation_X = pd.DataFrame(
        validation_values,
        columns=FEATURES,
        index=pd.RangeIndex(1000, 1000 + validation_count),
    )
    train_y = pd.Series(
        np.sin(train_values[:, 0]) + 0.3 * train_values[:, 1],
        index=train_X.index,
        name="C6H6(GT)",
    )
    validation_y = pd.Series(
        np.sin(validation_values[:, 0]) + 0.3 * validation_values[:, 1],
        index=validation_X.index,
        name="C6H6(GT)",
    )
    return train_X, train_y, validation_X, validation_y


def _small_model(**kwargs: object) -> RBFRegressor:
    options: dict[str, object] = {
        "seed": 13,
        "n_centers_candidates": (2, 3),
        "width_multiplier_candidates": (0.5, 1.0),
        "alpha_candidates": (0.0, 0.01),
    }
    options.update(kwargs)
    return RBFRegressor(**options)  # type: ignore[arg-type]


def test_rbf_implements_base_regressor_and_validates_inputs() -> None:
    train_X, train_y, validation_X, validation_y = _data()
    model = _small_model().fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=validation_y,
    )

    assert isinstance(model, BaseRegressor)
    prediction = model.predict(validation_X)
    assert prediction.shape == (len(validation_X),)
    assert np.isfinite(prediction).all()
    assert model.feature_names_in_.tolist() == list(FEATURES)

    with pytest.raises(ValueError, match="validation pair"):
        _small_model().fit(train_X, train_y)
    with pytest.raises(ValueError, match="both X_validation"):
        _small_model().fit(
            train_X,
            train_y,
            X_validation=validation_X,
        )


@pytest.mark.parametrize(
    "unsafe_feature",
    ["CO(GT)", "PT08.S2(NMHC)", "C6H6_lag1"],
)
def test_rbf_rejects_reference_sensor_and_derived_target_features(
    unsafe_feature: str,
) -> None:
    train_X, train_y, validation_X, validation_y = _data()
    unsafe_train = train_X.assign(**{unsafe_feature: train_y.to_numpy()})
    unsafe_validation = validation_X.assign(
        **{unsafe_feature: validation_y.to_numpy()}
    )
    with pytest.raises(ValueError, match="unsafe features"):
        _small_model().fit(
            unsafe_train,
            train_y,
            X_validation=unsafe_validation,
            y_validation=validation_y,
        )


def test_kmeans_and_output_fitting_use_train_data_only(monkeypatch) -> None:
    train_X, train_y, validation_X, validation_y = _data()
    kmeans_calls: list[tuple[dict[str, object], np.ndarray]] = []
    least_squares_calls: list[tuple[np.ndarray, np.ndarray]] = []

    class RecordingKMeans:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def fit(self, X: np.ndarray) -> "RecordingKMeans":
            kmeans_calls.append((self.kwargs, X.copy()))
            self.delegate = SklearnKMeans(**self.kwargs).fit(X)
            self.cluster_centers_ = self.delegate.cluster_centers_
            return self

    class RecordingLeastSquares(LeastSquaresTrainer):
        def fit(self, X, y, *, fit_intercept: bool, rcond):
            least_squares_calls.append((X.copy(), y.copy()))
            return super().fit(
                X,
                y,
                fit_intercept=fit_intercept,
                rcond=rcond,
            )

    monkeypatch.setattr(rbf_module, "KMeans", RecordingKMeans)
    model = _small_model(
        width_multiplier_candidates=(1.0,),
        alpha_candidates=(0.0,),
        trainer=RecordingLeastSquares(),
    ).fit(
        train_X,
        train_y,
        X_validation=validation_X.assign(
            **{FEATURES[0]: validation_X[FEATURES[0]] + 100_000.0}
        ),
        y_validation=validation_y + 500_000.0,
    )

    assert len(kmeans_calls) == 2  # once per distinct center count
    assert [call[0]["n_clusters"] for call in kmeans_calls] == [2, 3]
    assert all(call[0]["random_state"] == 13 for call in kmeans_calls)
    assert all(call[0]["n_init"] == 10 for call in kmeans_calls)
    assert all(call[0]["algorithm"] == "lloyd" for call in kmeans_calls)
    for _, values in kmeans_calls:
        np.testing.assert_array_equal(values, train_X.to_numpy())
    assert len(least_squares_calls) == 2
    for phi, fitted_y in least_squares_calls:
        assert phi.shape[0] == len(train_X)
        np.testing.assert_array_equal(fitted_y, train_y.to_numpy())
    assert model.centers_.shape[0] in (2, 3)

    fit_count = len(kmeans_calls), len(least_squares_calls)
    test_X = validation_X.iloc[:3].copy()
    test_X.loc[:, :] = 1_000_000.0
    test_predictions = model.predict(test_X)
    assert test_predictions.shape == (len(test_X),)
    assert np.isfinite(test_predictions).all()
    assert fit_count == (len(kmeans_calls), len(least_squares_calls))


def test_seed_repeats_kmeans_and_gaussian_values_are_finite() -> None:
    train_X, train_y, validation_X, validation_y = _data()
    first = _small_model(n_centers_candidates=(4,)).fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=validation_y,
    )
    second = _small_model(n_centers_candidates=(4,)).fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=validation_y,
    )
    np.testing.assert_array_equal(first.centers_, second.centers_)
    np.testing.assert_array_equal(
        first.coefficients_,
        second.coefficients_,
    )

    centers = np.array([[0.0, 0.0], [1.0, 0.0]])
    activations = rbf_module._gaussian_activations(
        np.array([[0.0, 0.0], [1.0, 0.0]]),
        centers,
        sigma=1.0,
    )
    assert np.isfinite(activations).all()
    assert activations[0, 0] == pytest.approx(1.0)
    assert activations[0, 1] == pytest.approx(np.exp(-0.5))
    with pytest.raises(ValueError, match="finite and positive"):
        rbf_module._gaussian_activations(np.zeros((1, 2)), centers, sigma=0.0)


def test_base_width_is_median_nearest_neighbor_distance() -> None:
    centers = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])

    # Nearest-neighbor distances are 3, 3 and 4; their median is 3.
    assert RBFRegressor._base_width(centers) == pytest.approx(3.0)


def test_alpha_zero_uses_least_squares_trainer() -> None:
    train_X, train_y, validation_X, validation_y = _data()

    class RecordingLeastSquares(LeastSquaresTrainer):
        calls = 0

        def fit(self, X, y, *, fit_intercept: bool, rcond):
            self.calls += 1
            return super().fit(
                X,
                y,
                fit_intercept=fit_intercept,
                rcond=rcond,
            )

    trainer = RecordingLeastSquares()
    _small_model(
        n_centers_candidates=(2,),
        width_multiplier_candidates=(1.0,),
        alpha_candidates=(0.0,),
        trainer=trainer,
    ).fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=validation_y,
    )
    assert trainer.calls == 1


def test_ridge_does_not_penalize_intercept() -> None:
    model = _small_model()
    phi = np.array(
        [[0.0, 1.0], [0.25, 0.75], [0.75, 0.25], [1.0, 0.0]],
        dtype=np.float64,
    )
    y = np.full(4, 6.25, dtype=np.float64)

    coefficients, intercept = model._fit_output(phi, y, alpha=1_000_000.0)

    assert intercept == pytest.approx(6.25, abs=1e-5)
    assert np.linalg.norm(coefficients) < 1e-5


def test_ridge_solution_matches_independent_augmented_least_squares() -> None:
    model = _small_model()
    phi = np.array(
        [[1.0, 0.0], [0.8, 0.2], [0.2, 0.8], [0.0, 1.0]],
        dtype=np.float64,
    )
    y = np.array([1.0, 1.5, 2.5, 4.0], dtype=np.float64)
    alpha = 0.7

    coefficients, intercept = model._fit_output(phi, y, alpha)

    # Independently construct the augmented system for
    # (1/n)||Phi w + b - y||^2 + alpha||w||^2. Its penalty block
    # contains no intercept column, so b is not regularized.
    design = np.column_stack((np.ones(len(phi)), phi))
    penalty = np.zeros((phi.shape[1], phi.shape[1] + 1), dtype=np.float64)
    penalty[:, 1:] = np.sqrt(len(phi) * alpha) * np.eye(phi.shape[1])
    expected = np.linalg.lstsq(
        np.vstack((design, penalty)),
        np.concatenate((y, np.zeros(phi.shape[1]))),
        rcond=None,
    )[0]

    np.testing.assert_allclose(coefficients, expected[1:])
    assert intercept == pytest.approx(expected[0])
    assert np.all(penalty[:, 0] == 0.0)


def test_invalid_centers_and_widths_are_explicit() -> None:
    train_X, train_y, validation_X, validation_y = _data(train_count=5)
    model = RBFRegressor(
        n_centers_candidates=(8,),
        width_multiplier_candidates=(1.0,),
        alpha_candidates=(0.0,),
    )
    with pytest.raises(ValueError, match="No valid RBF.*n_centers exceeds"):
        model.fit(
            train_X,
            train_y,
            X_validation=validation_X,
            y_validation=validation_y,
        )
    with pytest.raises(ValueError, match="positive integers"):
        RBFRegressor(n_centers_candidates=(0,))
    with pytest.raises(ValueError, match="finite and positive"):
        RBFRegressor(width_multiplier_candidates=(0.0,))
    assert rbf_module.RBFRegressor._base_width(np.zeros((2, 3))) is None


@pytest.mark.parametrize(
    ("invalid_center_count", "expected_reason", "duplicate_training_rows"),
    [
        (100, "n_centers exceeds the number of train observations", False),
        (3, "n_centers exceeds the number of distinct train rows", True),
    ],
)
def test_invalid_candidates_are_recorded_with_parameters_and_reasons(
    invalid_center_count: int,
    expected_reason: str,
    duplicate_training_rows: bool,
) -> None:
    train_X, train_y, validation_X, validation_y = _data()
    if duplicate_training_rows:
        train_X = pd.DataFrame(
            np.tile(np.array([[0.0] * len(FEATURES), [1.0] * len(FEATURES)]), (20, 1)),
            columns=FEATURES,
        )
        train_y = pd.Series(
            np.arange(len(train_X), dtype=np.float64),
            index=train_X.index,
            name="C6H6(GT)",
        )

    model = RBFRegressor(
        seed=13,
        n_centers_candidates=(2, invalid_center_count),
        width_multiplier_candidates=(1.0,),
        alpha_candidates=(0.0,),
    ).fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=validation_y,
    )

    assert model.invalid_candidates_ == (
        {
            "n_centers": invalid_center_count,
            "width_multiplier": None,
            "alpha": None,
            "reason": expected_reason,
        },
    )


def test_width_multiplier_sets_expected_sigma() -> None:
    train_X, train_y, validation_X, validation_y = _data()
    models = [
        _small_model(
            n_centers_candidates=(4,),
            width_multiplier_candidates=(multiplier,),
            alpha_candidates=(0.0,),
        ).fit(
            train_X,
            train_y,
            X_validation=validation_X,
            y_validation=validation_y,
        )
        for multiplier in (0.5, 2.0)
    ]

    assert models[0].sigma_ == pytest.approx(0.5 * models[0].base_width_)
    assert models[1].sigma_ == pytest.approx(2.0 * models[1].base_width_)
    assert models[0].base_width_ == pytest.approx(models[1].base_width_)
    assert models[1].sigma_ == pytest.approx(4.0 * models[0].sigma_)


def test_repeated_kmeans_centers_are_skipped_explicitly(monkeypatch) -> None:
    train_X, train_y, validation_X, validation_y = _data()

    class RepeatedCenters:
        def __init__(self, **kwargs: object) -> None:
            self.n_clusters = kwargs["n_clusters"]

        def fit(self, X: np.ndarray) -> "RepeatedCenters":
            self.cluster_centers_ = np.zeros((self.n_clusters, X.shape[1]))
            return self

    monkeypatch.setattr(rbf_module, "KMeans", RepeatedCenters)
    model = RBFRegressor(
        n_centers_candidates=(2,),
        width_multiplier_candidates=(1.0,),
        alpha_candidates=(0.0,),
    )
    with pytest.raises(ValueError, match="K-Means centers are repeated"):
        model.fit(
            train_X,
            train_y,
            X_validation=validation_X,
            y_validation=validation_y,
        )


def _raw_workbook(rows: int = 40) -> pd.DataFrame:
    timestamps = pd.date_range("2020-01-01", periods=rows, freq="h")
    values: dict[str, object] = {
        "Date": [stamp.strftime("%d/%m/%Y") for stamp in timestamps],
        "Time": [stamp.strftime("%H:%M:%S") for stamp in timestamps],
    }
    row = np.arange(rows, dtype=np.float64)
    for column_position, column in enumerate(EXPECTED_COLUMNS[2:]):
        values[column] = row * (column_position + 1) + column_position
    values["C6H6(GT)"] = np.sin(row / 5.0) + row / 10.0
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


def test_evaluation_records_selected_rbf_configuration_and_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _raw_workbook()
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: source.copy(deep=True))
    result = pipeline.run_pipeline(
        target_column="C6H6(GT)",
        feature_columns=FEATURES,
        train_end=datetime(2020, 1, 1, 20),
        validation_end=datetime(2020, 1, 2, 6),
        imputation_strategy="mean",
        scaling="standard",
    )
    model = _small_model(n_centers_candidates=(2, 3)).fit(
        result.X_train,
        result.y_train,
        X_validation=result.X_validation,
        y_validation=result.y_validation,
    )

    evaluation_result = evaluate_model(result, model, experiment_id="rbf-metadata")
    config = evaluation_result.configuration
    parameters = config["model"]["parameters"]
    assert parameters["selected_n_centers"] == model.n_centers_
    assert parameters["selected_sigma"] == model.sigma_
    assert parameters["selected_width_multiplier"] == model.width_multiplier_
    assert parameters["selected_alpha"] == model.alpha_
    assert parameters["seed"] == 13
    assert parameters["kmeans_n_init"] == 10
    assert parameters["kmeans_algorithm"] == "lloyd"
    assert parameters["n_centers_candidates"] == [2, 3]
    assert parameters["width_multiplier_candidates"] == [0.5, 1.0]
    assert parameters["alpha_candidates"] == [0.0, 0.01]
    assert config["preprocessing"] == {
        "imputation_strategy": "mean",
        "scaling": "standard",
        "fit_partition": "train",
    }
    assert config["seed"] == 13
    assert evaluation_result.metrics.loc[0, "seed"] == 13


def test_validation_changes_selection_without_changing_train_fit() -> None:
    train_X, train_y, validation_X, validation_y = _data()
    first = _small_model().fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=validation_y,
    )
    second = _small_model().fit(
        train_X,
        train_y,
        X_validation=validation_X,
        y_validation=-validation_y,
    )

    assert (first.n_centers_, first.width_multiplier_, first.alpha_) != (
        second.n_centers_,
        second.width_multiplier_,
        second.alpha_,
    )

    # Validation changes candidate selection, while each selected parameter
    # set still maps back to centers and output weights fitted on train only.
    for model in (first, second):
        train_values = train_X.to_numpy(dtype=np.float64)
        expected_centers = SklearnKMeans(
            n_clusters=model.n_centers_,
            random_state=model.seed,
            n_init=10,
            algorithm="lloyd",
        ).fit(train_values).cluster_centers_
        np.testing.assert_array_equal(model.centers_, expected_centers)
        train_phi = rbf_module._gaussian_activations(
            train_values,
            expected_centers,
            model.sigma_,
        )
        expected_weights, expected_intercept = model._fit_output(
            train_phi,
            train_y.to_numpy(dtype=np.float64),
            model.alpha_,
        )
        np.testing.assert_allclose(model.coefficients_, expected_weights)
        assert model.intercept_ == pytest.approx(expected_intercept)
    assert np.isfinite(first.predict(validation_X)).all()
    assert np.isfinite(second.predict(validation_X)).all()
