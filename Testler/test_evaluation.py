"""Synthetic tests for evaluation, diagnostics, and result persistence."""

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from Kaynak_Kodlar import evaluation as evaluation_module
from Kaynak_Kodlar import pipeline
from Kaynak_Kodlar.data.loader import EXPECTED_COLUMNS
from Kaynak_Kodlar.evaluation import (
    UNDEFINED_METRIC,
    EvaluationResult,
    _observation_ids,
    compare_evaluations,
    create_diagnostic_figures,
    evaluate_model,
    evaluate_predictions,
    save_evaluation,
)
from Kaynak_Kodlar.metrics.metrics import (
    calculate_r2,
    calculate_regression_metrics,
    calculate_relative_metrics,
    calculate_spearman,
)
from Kaynak_Kodlar.models import MLP, LinearRegression
from Kaynak_Kodlar.training import TorchTrainer


def _source(*, zero_test_target: bool = False) -> pd.DataFrame:
    rows = 12
    row = np.arange(rows, dtype=np.float64)
    data: dict[str, object] = {
        "Date": ["01/01/2020"] * rows,
        "Time": [f"{hour:02d}:00:00" for hour in range(rows)],
    }
    for offset, column in enumerate(EXPECTED_COLUMNS[2:]):
        data[column] = row + offset + 1.0
    data["PT08.S1(CO)"] = row + 1.0
    data["T"] = row * 0.25 + 2.0
    data["CO(GT)"] = 2.0 * row + 1.5
    if zero_test_target:
        data["CO(GT)"][8] = 0.0  # type: ignore[index]
    frame = pd.DataFrame(data, columns=EXPECTED_COLUMNS)
    frame.index = [8, 8, 3, 10, 3, 1, 7, 2, 7, 0, 4, 4]
    return frame


def _pipeline_result(
    monkeypatch: pytest.MonkeyPatch,
    *,
    target_column: str = "CO(GT)",
    zero_test_target: bool = False,
    train_end_hour: int = 4,
    validation_end_hour: int = 8,
    features: list[str] | None = None,
    allow_c6h6_s2_sensitivity: bool = False,
) -> pipeline.PipelineResult:
    source = _source(zero_test_target=zero_test_target)
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: source.copy(deep=True))
    return pipeline.run_pipeline(
        target_column=target_column,
        train_end=datetime(2020, 1, 1, train_end_hour),
        validation_end=datetime(2020, 1, 1, validation_end_hour),
        imputation_strategy="mean",
        feature_columns=features or ["PT08.S1(CO)", "T"],
        allow_c6h6_s2_sensitivity=allow_c6h6_s2_sensitivity,
        scaling="standard",
    )


def _fit_linear(result: pipeline.PipelineResult) -> LinearRegression:
    return LinearRegression().fit(result.X_train, result.y_train)


def _fit_mlp(result: pipeline.PipelineResult) -> MLP:
    trainer = TorchTrainer(
        optimizer="sgd",
        learning_rate=0.001,
        epochs=5,
        batch_size=None,
        seed=17,
    )
    return MLP(trainer, hidden_layers=(3,), activation="tanh").fit(
        result.X_train,
        result.y_train,
        X_validation=result.X_validation,
        y_validation=result.y_validation,
    )


def test_evaluation_table_preserves_actual_predictions_residual_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = _fit_linear(result)
    evaluation = evaluate_model(
        result,
        model,
        experiment_id="linear-test",
        target_unit="ppm",
    )

    table = evaluation.predictions
    np.testing.assert_array_equal(table["actual"], result.y_test.to_numpy())
    np.testing.assert_array_equal(table["predicted"], model.predict(result.X_test))
    np.testing.assert_array_equal(
        table["residual"],
        table["predicted"].to_numpy() - table["actual"].to_numpy(),
    )
    assert table["test_position"].tolist() == list(range(len(result.X_test)))
    assert table["row_index"].tolist() == result.X_test.index.tolist()
    assert table["Date"].tolist() == result.metadata_test["Date"].tolist()
    assert table["Time"].tolist() == result.metadata_test["Time"].tolist()
    assert table["observation_id"].is_unique
    assert evaluation.configuration["target"] == {
        "column": "CO(GT)",
        "unit": "ppm",
    }
    assert evaluation.configuration["data_source"]["value"] is None
    assert "unavailable" in evaluation.configuration["data_source"]["status"]


def test_observation_ids_disambiguate_duplicates_and_track_order() -> None:
    indexes = [4, 4, 4]
    metadata = {"Date": ["01/01/2020"] * 3, "Time": ["00:00"] * 3}
    actual = [1.0, 2.0, 1.0]

    identifiers = _observation_ids(indexes, metadata, actual)
    reversed_identifiers = _observation_ids(
        indexes,
        metadata,
        [2.0, 1.0, 1.0],
    )
    changed_metadata = _observation_ids(
        indexes,
        {"Date": ["01/01/2020", "01/01/2020", "02/01/2020"],
         "Time": ["00:00"] * 3},
        actual,
    )

    assert len(set(identifiers)) == 3
    assert identifiers != reversed_identifiers
    assert identifiers != changed_metadata
    assert identifiers[0] != identifiers[1]


def test_evaluation_metrics_match_existing_metric_functions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = _fit_linear(result)
    evaluation = evaluate_model(result, model, experiment_id="metric-check")
    actual = result.y_test.to_numpy(dtype=np.float64)
    predicted = model.predict(result.X_test)
    row = evaluation.metrics.iloc[0]
    expected = {
        **calculate_regression_metrics(actual, predicted),
        "r2": calculate_r2(actual, predicted),
        **calculate_relative_metrics(actual, predicted),
    }

    for name, value in expected.items():
        assert row[name] == value
    assert row["model"] == "LinearRegression"
    assert row["target"] == "CO(GT)"
    assert row["experiment_type"] == "primary"
    assert json.loads(row["features"]) == ["PT08.S1(CO)", "T"]
    assert row["test_observations"] == len(result.X_test)


def test_model_independent_sequence_evaluation_and_metrics() -> None:
    timestamps = pd.date_range("2024-01-01", periods=4, freq="h")
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    predicted = np.array([1.5, 2.0, 2.5, 5.0])
    evaluation = evaluate_predictions(
        actual,
        predicted,
        timestamps=timestamps,
        observation_ids=[f"obs-{index}" for index in range(4)],
        target="C6H6(GT)",
        model_name="SequenceExample",
        feature_columns=["PT08.S1(CO)", "T"],
        input_type="sequence",
        window_length=6,
        seed=23,
        configuration={"optimizer": "adam"},
        training_time=1.25,
        parameter_count=47,
        source_file={
            "repository_relative_path": "Veri_Seti/raw/AirQualityUCI.xlsx",
            "sha256": "a" * 64,
        },
    )

    row = evaluation.metrics.iloc[0]
    assert evaluation.input_type == "sequence"
    assert evaluation.window_length == 6
    assert evaluation.seed == 23
    assert evaluation.training_time == 1.25
    assert evaluation.parameter_count == 47
    assert evaluation.timestamp == tuple(timestamps)
    np.testing.assert_array_equal(evaluation.y_true, actual)
    np.testing.assert_array_equal(evaluation.y_pred, predicted)
    assert row["mae"] == calculate_regression_metrics(actual, predicted)["mae"]
    assert row["rmse"] == calculate_regression_metrics(actual, predicted)["rmse"]
    assert row["r2"] == calculate_r2(actual, predicted)
    assert row["spearman"] == calculate_spearman(actual, predicted)
    assert evaluation.configuration["supplied_configuration"] == {
        "optimizer": "adam"
    }
    assert evaluation.configuration["target"]["unit"] == "µg/m³"
    assert evaluation.configuration["source_file"] == {
        "repository_relative_path": "Veri_Seti/raw/AirQualityUCI.xlsx",
        "sha256": "a" * 64,
    }


def test_pointwise_evaluation_saves_source_provenance_and_target_unit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result = _pipeline_result(monkeypatch, target_column="C6H6(GT)")
    relative_path = "Veri_Seti/raw/AirQualityUCI.xlsx"
    digest = "b" * 64
    result = replace(
        result,
        source_relative_path=relative_path,
        source_sha256=digest,
    )
    evaluation = evaluate_model(
        result,
        _fit_linear(result),
        experiment_id="source-metadata",
    )
    paths = save_evaluation(evaluation, results_root=tmp_path)
    saved = json.loads(paths["configuration"].read_text(encoding="utf-8"))

    assert saved["source_file"] == {
        "repository_relative_path": relative_path,
        "sha256": digest,
    }
    assert saved["target"] == {"column": "C6H6(GT)", "unit": "µg/m³"}


def test_save_evaluation_accepts_legacy_configuration_without_source_metadata(
    tmp_path: Path,
) -> None:
    evaluation = evaluate_predictions(
        [1.0, 2.0, 3.0],
        [1.1, 1.9, 3.2],
        timestamps=pd.date_range("2024-01-01", periods=3, freq="h"),
        observation_ids=["legacy-1", "legacy-2", "legacy-3"],
        target="CO(GT)",
        model_name="LegacyEvaluation",
    )
    old_configuration = evaluation.configuration
    old_configuration.pop("source_file")
    old_evaluation = replace(evaluation, configuration=old_configuration)

    paths = save_evaluation(old_evaluation, results_root=tmp_path)

    saved = json.loads(paths["configuration"].read_text(encoding="utf-8"))
    assert "source_file" not in saved
    assert saved["target"] == {"column": "CO(GT)", "unit": None}


def test_compare_pointwise_and_sequence_predictions_checks_common_order() -> None:
    timestamps = pd.date_range("2024-01-01", periods=3, freq="h")
    common = {
        "timestamps": timestamps,
        "observation_ids": ["a", "b", "c"],
        "target": "C6H6(GT)",
    }
    pointwise = evaluate_predictions(
        [1.0, 2.0, 3.0],
        [1.1, 2.1, 3.1],
        model_name="PointwiseExample",
        input_type="pointwise",
        **common,
    )
    sequence = evaluate_predictions(
        [1.0, 2.0, 3.0],
        [1.2, 2.2, 3.2],
        model_name="SequenceExample",
        input_type="sequence",
        window_length=12,
        **common,
    )

    comparison = compare_evaluations([pointwise, sequence])
    assert comparison["model"].tolist() == ["PointwiseExample", "SequenceExample"]
    assert pointwise.predictions["timestamp"].tolist() == timestamps.tolist()

    altered = sequence.predictions
    altered.loc[1, "timestamp"] = timestamps[1] + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="same timestamps"):
        compare_evaluations([pointwise, replace(sequence, predictions=altered)])

    altered = sequence.predictions
    altered.loc[1, "observation_id"] = "different"
    with pytest.raises(ValueError, match="same test observation identities"):
        compare_evaluations([pointwise, replace(sequence, predictions=altered)])

    altered = sequence.predictions
    altered.loc[1, "actual"] = 99.0
    with pytest.raises(ValueError, match="actual values differ"):
        compare_evaluations([pointwise, replace(sequence, predictions=altered)])


def test_evaluate_predictions_preserves_signed_mre_and_zero_handling() -> None:
    timestamps = pd.date_range("2024-02-01", periods=3, freq="h")
    values = evaluate_predictions(
        [1.0, 2.0, 4.0],
        [2.0, 1.0, 4.0],
        timestamps=timestamps,
        observation_ids=["a", "b", "c"],
        target="C6H6(GT)",
        model_name="Dummy",
    )
    assert values.metrics.loc[0, "mre"] == pytest.approx(1.0 / 6.0)
    assert values.metrics.loc[0, "mape"] == pytest.approx(50.0)

    zero_target = evaluate_predictions(
        [0.0, 2.0, 4.0],
        [0.1, 2.0, 4.0],
        timestamps=timestamps,
        observation_ids=["a", "b", "c"],
        target="C6H6(GT)",
        model_name="Dummy",
    )
    assert zero_target.metrics.loc[0, "mre"] == UNDEFINED_METRIC
    assert zero_target.metrics.loc[0, "mape"] == UNDEFINED_METRIC


@pytest.mark.parametrize(
    ("prediction", "ids", "window_length", "message"),
    [
            ([1.0], ["a", "b"], 6, "same number of values"),
        ([1.0, np.nan], ["a", "b"], 6, "finite"),
        ([1.0, 2.0], ["a", "a"], 6, "unique"),
        ([1.0, 2.0], ["a", "b"], 5, "6, 12, or 24"),
    ],
)
def test_evaluate_predictions_rejects_invalid_prediction_metadata(
    prediction, ids, window_length, message
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        evaluate_predictions(
            [1.0, 2.0],
            prediction,
            timestamps=pd.date_range("2024-01-01", periods=2, freq="h"),
            observation_ids=ids,
            target="C6H6(GT)",
            model_name="Dummy",
            input_type="sequence",
            window_length=window_length,
        )


@pytest.mark.parametrize(
    ("actual", "predicted", "timestamp_count", "message"),
    [
        ([[1.0, 2.0]], [1.0, 2.0], 2, "one-dimensional"),
        ([1.0, 2.0], [[1.0], [2.0]], 2, "one-dimensional"),
        ([1.0], [1.0, 2.0], 2, "same number of values"),
        ([1.0, np.inf], [1.0, 2.0], 2, "finite"),
        ([1.0, 2.0], [1.0, np.nan], 2, "finite"),
        ([1.0, 2.0], [1.0, 2.0], 1, "must align"),
    ],
)
def test_prediction_vectors_are_validated_before_metrics(
    monkeypatch: pytest.MonkeyPatch,
    actual,
    predicted,
    timestamp_count,
    message,
) -> None:
    monkeypatch.setattr(
        evaluation_module,
        "calculate_regression_metrics",
        lambda *_: pytest.fail("metrics ran before input validation"),
    )
    with pytest.raises((TypeError, ValueError), match=message):
        evaluate_predictions(
            actual,
            predicted,
            timestamps=pd.date_range("2024-01-01", periods=timestamp_count, freq="h"),
            observation_ids=[f"id-{index}" for index in range(timestamp_count)],
            target="C6H6(GT)",
            model_name="Dummy",
        )


def test_prediction_metadata_validation_is_preserved() -> None:
    timestamps = pd.date_range("2024-01-01", periods=2, freq="h")
    common = {
        "y_true": [1.0, 2.0],
        "y_pred": [1.0, 2.0],
        "timestamps": timestamps,
        "observation_ids": ["a", "b"],
        "target": "C6H6(GT)",
        "model_name": "Dummy",
    }
    with pytest.raises(ValueError, match="target must not appear"):
        evaluate_predictions(**common, feature_columns=["C6H6(GT)"])
    with pytest.raises(ValueError, match="chronological order"):
        evaluate_predictions(**{**common, "timestamps": timestamps[::-1]})
    with pytest.raises(ValueError, match="observation_ids must be unique"):
        evaluate_predictions(**{**common, "observation_ids": ["a", "a"]})


@pytest.mark.parametrize(
    ("actual", "predicted", "expected"),
    [
        ([1, 1, 2, 3], [5, 5, 7, 8], 1.0),
        ([1, 1, 2, 3], [8, 8, 7, 5], -1.0),
    ],
)
def test_spearman_handles_ties_and_reversed_order(actual, predicted, expected) -> None:
    assert calculate_spearman(actual, predicted) == pytest.approx(expected)


def test_spearman_constant_input_is_explicitly_undefined() -> None:
    with pytest.raises(ValueError, match="constant input"):
        calculate_spearman([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])

    evaluation = evaluate_predictions(
        [1.0, 2.0, 3.0],
        [4.0, 4.0, 4.0],
        timestamps=pd.date_range("2024-01-01", periods=3, freq="h"),
        observation_ids=["a", "b", "c"],
        target="C6H6(GT)",
        model_name="Dummy",
    )
    assert evaluation.metrics.loc[0, "spearman"] == UNDEFINED_METRIC
    assert json.loads(evaluation.metrics.loc[0, "undefined_metrics"])[
        "spearman"
    ].endswith("constant input")


def test_sensitivity_experiment_type_is_in_metrics_and_saved_csv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(
        monkeypatch,
        target_column="C6H6(GT)",
        features=["PT08.S2(NMHC)", "T"],
        allow_c6h6_s2_sensitivity=True,
    )
    evaluation = evaluate_model(
        result, _fit_linear(result), experiment_id="s2-sensitivity"
    )

    assert evaluation.metrics.loc[0, "experiment_type"] == "c6h6_s2_sensitivity"
    paths = save_evaluation(evaluation, results_root=tmp_path)
    saved = pd.read_csv(paths["metrics"])
    assert "experiment_type" in saved.columns
    assert saved.loc[0, "experiment_type"] == "c6h6_s2_sensitivity"


def test_compare_evaluations_preserves_experiment_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary_result = _pipeline_result(
        monkeypatch, target_column="C6H6(GT)", features=["PT08.S1(CO)", "T"]
    )
    primary = evaluate_model(
        primary_result, _fit_linear(primary_result), experiment_id="primary"
    )
    sensitivity_result = _pipeline_result(
        monkeypatch,
        target_column="C6H6(GT)",
        features=["PT08.S2(NMHC)", "T"],
        allow_c6h6_s2_sensitivity=True,
    )
    sensitivity = evaluate_model(
        sensitivity_result,
        _fit_linear(sensitivity_result),
        experiment_id="sensitivity",
    )

    comparison = compare_evaluations([primary, sensitivity])

    assert comparison["experiment_type"].tolist() == [
        "primary", "c6h6_s2_sensitivity"
    ]


def test_s2_sensitivity_is_recorded_as_a_separate_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: source.copy(deep=True))
    result = pipeline.run_pipeline(
        target_column="C6H6(GT)",
        feature_columns=["PT08.S2(NMHC)", "T"],
        allow_c6h6_s2_sensitivity=True,
        train_end=datetime(2020, 1, 1, 4),
        validation_end=datetime(2020, 1, 1, 8),
        imputation_strategy="mean",
        scaling="standard",
    )
    evaluation = evaluate_model(result, _fit_linear(result), experiment_id="s2-sensitivity")

    assert result.prepared_dataset.experiment_type == "c6h6_s2_sensitivity"
    assert evaluation.configuration["experiment_type"] == "c6h6_s2_sensitivity"
    assert evaluation.configuration["features"] == ["PT08.S2(NMHC)", "T"]


def test_evaluation_never_calls_fit_or_trainer_fit_on_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = _fit_linear(result)

    def forbidden_fit(*args: object, **kwargs: object) -> None:
        raise AssertionError("Evaluation must not fit a model")

    monkeypatch.setattr(model, "fit", forbidden_fit)
    evaluation = evaluate_model(result, model)

    assert len(evaluation.predictions) == len(result.X_test)


@pytest.mark.parametrize("model_kind", ["linear", "mlp"])
def test_evaluate_rejects_unfitted_models(
    monkeypatch: pytest.MonkeyPatch,
    model_kind: str,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = (
        LinearRegression()
        if model_kind == "linear"
        else MLP(
            TorchTrainer(
                optimizer="sgd",
                learning_rate=0.001,
                epochs=1,
                seed=17,
            )
        )
    )
    with pytest.raises(RuntimeError, match="successfully fitted"):
        evaluate_model(result, model)


def test_comparison_requires_same_ordered_target_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_result = _pipeline_result(monkeypatch)
    first = evaluate_model(
        first_result,
        _fit_linear(first_result),
        experiment_id="feature-set-a",
    )
    second_result = _pipeline_result(
        monkeypatch,
        features=["PT08.S1(CO)"],
    )
    second = evaluate_model(
        second_result,
        _fit_linear(second_result),
        experiment_id="feature-set-b",
    )

    comparison = compare_evaluations([first, second])
    assert comparison["model"].tolist() == ["LinearRegression", "LinearRegression"]
    assert comparison["test_observations"].tolist() == [4, 4]
    assert comparison["experiment_id"].tolist() == [
        "feature-set-a",
        "feature-set-b",
    ]
    assert [json.loads(value) for value in comparison["features"]] == [
        ["PT08.S1(CO)", "T"],
        ["PT08.S1(CO)"],
    ]

    reordered = replace(
        second,
        predictions=second.predictions.iloc[::-1].reset_index(drop=True),
    )
    with pytest.raises(ValueError, match="same test observation identities"):
        compare_evaluations([first, reordered])

    different_split = _pipeline_result(
        monkeypatch,
        train_end_hour=3,
        validation_end_hour=7,
    )
    other = evaluate_model(
        different_split,
        _fit_linear(different_split),
        experiment_id="different-test-rows",
    )
    with pytest.raises(ValueError, match="same test observation identities"):
        compare_evaluations([first, other])

    another_target = _pipeline_result(
        monkeypatch,
        target_column="C6H6(GT)",
    )
    target_evaluation = evaluate_model(
        another_target,
        _fit_linear(another_target),
        experiment_id="different-target",
    )
    with pytest.raises(ValueError, match="same target variable"):
        compare_evaluations([first, target_evaluation])


def test_relative_metric_undefined_values_are_recorded_and_saved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(monkeypatch, zero_test_target=True)
    model = _fit_linear(result)

    evaluation = evaluate_model(result, model, experiment_id="zero-target")
    row = evaluation.metrics.iloc[0]
    undefined = json.loads(row["undefined_metrics"])

    assert row["mae"] == calculate_regression_metrics(
        result.y_test.to_numpy(), model.predict(result.X_test)
    )["mae"]
    assert row["mre"] == row["std_re"] == row["mape"] == UNDEFINED_METRIC
    assert undefined == {
        "mape": "Relative metrics are undefined when y_true contains zero",
        "mre": "Relative metrics are undefined when y_true contains zero",
        "std_re": "Relative metrics are undefined when y_true contains zero",
    }

    first = evaluate_model(result, model, experiment_id="zero-target-first")
    comparison = compare_evaluations([first, evaluation])
    assert comparison["mape"].tolist() == [UNDEFINED_METRIC, UNDEFINED_METRIC]
    assert comparison["undefined_metrics"].tolist() == [
        row["undefined_metrics"],
        row["undefined_metrics"],
    ]

    paths = save_evaluation(evaluation, results_root=tmp_path)
    saved_metrics = pd.read_csv(paths["metrics"], dtype=str)
    assert saved_metrics.loc[0, "mape"] == UNDEFINED_METRIC
    saved_config_text = paths["configuration"].read_text(encoding="utf-8")
    saved_configuration = json.loads(saved_config_text, parse_constant=lambda v: v)
    assert saved_configuration["metrics"]["mape"] == UNDEFINED_METRIC
    assert saved_configuration["undefined_metrics"] == undefined
    assert "NaN" not in saved_config_text and "Infinity" not in saved_config_text


def test_r2_undefined_metrics_are_explicit_and_other_metrics_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source()
    source["CO(GT)"] = 3.0
    monkeypatch.setattr(pipeline, "load_dataset", lambda **_: source.copy(deep=True))
    result = pipeline.run_pipeline(
        target_column="CO(GT)",
        train_end=datetime(2020, 1, 1, 4),
        validation_end=datetime(2020, 1, 1, 8),
        imputation_strategy="mean",
        feature_columns=["PT08.S1(CO)", "T"],
        scaling="standard",
    )
    model = _fit_linear(result)

    evaluation = evaluate_model(result, model, experiment_id="constant-target")
    row = evaluation.metrics.iloc[0]

    # Floating-point least squares may leave ~1e-16 residuals on a constant target.
    assert row["mae"] == pytest.approx(0.0, abs=1e-12)
    assert row["r2"] == UNDEFINED_METRIC
    assert json.loads(row["undefined_metrics"]) == {
        "r2": "R2 is undefined for a constant target",
        "spearman": "Spearman correlation is undefined for a constant input",
    }
    assert isinstance(row["mape"], float)


def test_single_test_observation_keeps_metrics_with_undefined_r2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _pipeline_result(
        monkeypatch,
        train_end_hour=4,
        validation_end_hour=11,
    )
    model = _fit_linear(result)

    evaluation = evaluate_model(result, model, experiment_id="single-test-row")

    assert len(evaluation.predictions) == 1
    assert evaluation.metrics.loc[0, "r2"] == UNDEFINED_METRIC
    assert evaluation.metrics.loc[0, "mae"] >= 0.0
    assert json.loads(evaluation.metrics.loc[0, "undefined_metrics"]) == {
        "r2": "R2 requires at least two observations",
        "spearman": "Spearman correlation requires at least two observations",
    }


def test_evaluation_result_payloads_are_defensive_deep_copies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = _fit_linear(result)
    original = evaluate_model(result, model, experiment_id="immutable-source")
    source_predictions = original.predictions
    source_predictions["Date"] = source_predictions["Date"].astype(object)
    source_predictions.at[0, "Date"] = ["nested", {"year": 2020}]
    source_metrics = original.metrics
    source_metrics.at[0, "experiment_id"] = "immutable-copy"
    source_metrics.at[0, "mae"] = 999.0
    source_configuration = original.configuration
    source_configuration["model"]["parameters"]["nested"] = {"items": [1]}

    evaluation = EvaluationResult(
        experiment_id="immutable-copy",
        model_name=original.model_name,
        target_column=original.target_column,
        feature_columns=original.feature_columns,
        predictions=source_predictions,
        metrics=source_metrics,
        configuration=source_configuration,
        history=original.history,
    )
    source_predictions.at[0, "Date"].append("source mutation")
    source_metrics.at[0, "mae"] = 1234.0
    source_configuration["model"]["parameters"]["nested"]["items"].append(2)

    returned_predictions = evaluation.predictions
    returned_predictions.at[0, "actual"] = -999.0
    returned_predictions.at[0, "Date"].append("getter mutation")
    returned_metrics = evaluation.metrics
    returned_metrics.at[0, "mae"] = 4321.0
    returned_configuration = evaluation.configuration
    returned_configuration["model"]["parameters"]["nested"]["items"].append(3)

    assert evaluation.predictions.at[0, "actual"] == original.predictions.at[0, "actual"]
    assert evaluation.predictions.at[0, "Date"] == ["nested", {"year": 2020}]
    assert evaluation.metrics.at[0, "mae"] == 999.0
    assert evaluation.configuration["model"]["parameters"]["nested"] == {
        "items": [1]
    }
    comparison = compare_evaluations([original, evaluation])
    assert comparison["experiment_id"].tolist() == [
        "immutable-source",
        "immutable-copy",
    ]

    paths = save_evaluation(evaluation, results_root=tmp_path)
    saved_predictions = pd.read_csv(paths["predictions"])
    saved_metrics = pd.read_csv(paths["metrics"])
    assert saved_predictions.loc[0, "actual"] == original.predictions.at[0, "actual"]
    assert saved_metrics.loc[0, "mae"] == 999.0


def test_actual_prediction_and_residual_figures_have_reference_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _pipeline_result(monkeypatch)
    evaluation = evaluate_model(
        result,
        _fit_linear(result),
        experiment_id="plot-check",
        target_unit="ppm",
    )
    figures = create_diagnostic_figures(evaluation, target_unit="ppm")

    assert set(figures) == {"actual_vs_predicted", "residuals"}
    actual_axes = figures["actual_vs_predicted"].axes[0]
    assert actual_axes.lines[0].get_label() == "y = x"
    np.testing.assert_array_equal(
        actual_axes.lines[0].get_xdata(),
        actual_axes.lines[0].get_ydata(),
    )
    assert "ppm" in actual_axes.get_xlabel()
    residual_axes = figures["residuals"].axes[0]
    assert residual_axes.lines[0].get_label() == "zero residual"
    np.testing.assert_array_equal(residual_axes.lines[0].get_ydata(), [0.0, 0.0])
    for figure in figures.values():
        figure.clear()


def test_mlp_loss_figure_uses_history_and_marks_best_epoch_and_early_stop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = _fit_mlp(result)
    history = model.history_
    assert history.validation_losses
    assert history.best_epoch == int(np.argmin(history.validation_losses)) + 1
    assert history.epochs_completed == len(history.train_losses)
    assert history.epochs_completed == len(history.validation_losses)
    assert history.best_weights_restored is True
    best_validation_loss = history.validation_losses[history.best_epoch - 1]
    restored_network = model.network_
    validation_tensor = torch.tensor(
        result.X_validation.to_numpy(dtype=np.float64, copy=True),
        dtype=next(restored_network.parameters()).dtype,
    )
    restored_validation_predictions = restored_network(
        validation_tensor
    ).detach().cpu().numpy().reshape(-1)
    restored_validation_mse = float(
        np.mean(
            (restored_validation_predictions - result.y_validation.to_numpy()) ** 2
        )
    )
    assert restored_validation_mse == pytest.approx(best_validation_loss, rel=1e-6)

    def forbidden_fit(*args: object, **kwargs: object) -> None:
        raise AssertionError("Evaluation must not retrain the MLP")

    monkeypatch.setattr(model.trainer, "fit", forbidden_fit)
    evaluation = evaluate_model(
        result,
        model,
        experiment_id="mlp-plot",
    )
    history_configuration = evaluation.configuration["training_history"]
    assert history_configuration["train_losses"] == list(history.train_losses)
    assert history_configuration["validation_losses"] == list(
        history.validation_losses
    )
    assert history_configuration["best_epoch"] == history.best_epoch
    assert history_configuration["best_weights_restored"] is True
    assert history_configuration["losses_recomputed_after_best_weight_restore"] is False
    figures = create_diagnostic_figures(evaluation)

    assert "training_loss" in figures
    axes = figures["training_loss"].axes[0]
    assert axes.lines[0].get_label() == "Train MSE"
    assert axes.lines[1].get_label() == "Validation MSE"
    assert axes.lines[2].get_label() == (
        f"Best validation epoch: {history.best_epoch}"
    )
    assert ("Early stopping occurred" in axes.texts[0].get_text()) == (
        history.stopped_early
    )
    assert "squared target units" in axes.get_ylabel()
    assert "restored from best validation epoch" in axes.texts[0].get_text()
    assert "not recomputed" in axes.texts[0].get_text()
    for figure in figures.values():
        figure.clear()
    saved = save_evaluation(evaluation, results_root=tmp_path)
    assert saved["training_loss"].exists()
    saved_configuration = json.loads(
        saved["configuration"].read_text(encoding="utf-8")
    )
    assert saved_configuration["training_history"]["best_epoch"] == history.best_epoch
    assert saved_configuration["training_history"]["best_weights_restored"] is True


def test_linear_regression_has_no_training_loss_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _pipeline_result(monkeypatch)
    evaluation = evaluate_model(
        result,
        _fit_linear(result),
        experiment_id="linear-no-loss",
    )

    assert "training_loss" not in create_diagnostic_figures(evaluation)


def test_save_evaluation_writes_csv_json_and_png_without_overwriting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(monkeypatch)
    evaluation = evaluate_model(
        result,
        _fit_linear(result),
        experiment_id="save-check",
        data_source="synthetic-workbook.xlsx",
        target_unit="ppm",
    )
    paths = save_evaluation(evaluation, results_root=tmp_path)

    assert paths["predictions"].parent == tmp_path / "metrics"
    assert paths["metrics"].exists()
    assert paths["configuration"].exists()
    assert paths["actual_vs_predicted"].read_bytes().startswith(b"\x89PNG")
    assert paths["residuals"].read_bytes().startswith(b"\x89PNG")
    prediction_csv = pd.read_csv(paths["predictions"])
    assert prediction_csv["observation_id"].tolist() == (
        evaluation.predictions["observation_id"].tolist()
    )
    np.testing.assert_allclose(
        prediction_csv["residual"],
        prediction_csv["predicted"] - prediction_csv["actual"],
    )
    metrics_csv = pd.read_csv(paths["metrics"])
    assert metrics_csv.loc[0, "experiment_id"] == "save-check"
    assert "experiment_type" in metrics_csv.columns
    assert metrics_csv.loc[0, "experiment_type"] == "primary"
    config_text = paths["configuration"].read_text(encoding="utf-8")
    configuration = json.loads(config_text)
    assert configuration["experiment_id"] == "save-check"
    assert configuration["experiment_type"] == "primary"
    assert configuration["data_source"]["value"] == "synthetic-workbook.xlsx"
    assert configuration["split"]["partitions"]["test"]["observations"] == 4
    assert len(configuration["test_observation_ids"]) == 4
    assert configuration["preprocessing"] == {
        "imputation_strategy": "mean",
        "scaling": "standard",
        "fit_partition": "train",
    }
    assert {
        "python",
        "numpy",
        "pandas",
        "scikit-learn",
        "pytorch",
        "matplotlib",
    }.issubset(configuration["software_versions"])
    assert list(metrics_csv.columns[:6]) == [
        "experiment_id",
        "model",
        "target",
        "experiment_type",
        "features",
        "test_observations",
    ]
    for path in paths.values():
        original = path.read_bytes()
        with pytest.raises(FileExistsError):
            save_evaluation(evaluation, results_root=tmp_path)
        assert path.read_bytes() == original


def test_json_serialization_preserves_numpy_and_timestamp_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = _fit_linear(result)
    evaluation = evaluate_model(
        result,
        model,
        experiment_id="typed-values",
        model_parameters={
            "numpy_integer": np.int64(7),
            "numpy_float": np.float64(0.25),
            "numpy_scalar_array": np.array(9),
            "timestamp": pd.Timestamp("2020-01-01T00:00:00"),
        },
    )
    paths = save_evaluation(evaluation, results_root=tmp_path)
    configuration = json.loads(paths["configuration"].read_text(encoding="utf-8"))
    parameters = configuration["model"]["parameters"]["caller_supplied"]

    assert configuration["experiment_id"] == "typed-values"
    assert parameters["numpy_integer"] == 7
    assert parameters["numpy_float"] == 0.25
    assert parameters["numpy_scalar_array"] == 9
    assert parameters["timestamp"] == {
        "__type__": "pandas.Timestamp",
        "value": "2020-01-01T00:00:00",
    }


def test_strict_json_rejects_non_finite_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(monkeypatch)
    model = _fit_linear(result)
    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_model(
            result,
            model,
            experiment_id="invalid-json-input",
            model_parameters={"invalid": np.inf},
        )

    evaluation = evaluate_model(result, model, experiment_id="strict-json")
    configuration = dict(evaluation.configuration)
    configuration["invalid"] = float("nan")
    invalid_evaluation = replace(evaluation, configuration=configuration)
    with pytest.raises(ValueError, match="Non-finite"):
        save_evaluation(invalid_evaluation, results_root=tmp_path)
    assert list((tmp_path / "metrics").iterdir()) == []


def test_save_evaluation_rolls_back_new_files_and_preserves_existing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    result = _pipeline_result(monkeypatch)
    evaluation = evaluate_model(
        result,
        _fit_linear(result),
        experiment_id="rollback-check",
    )
    metrics_directory = tmp_path / "metrics"
    metrics_directory.mkdir(parents=True)
    preexisting = metrics_directory / (
        "rollback-check_CO-GT_LinearRegression_metrics.csv"
    )
    preexisting.write_text("preserve me", encoding="utf-8")
    original_open = Path.open

    def fail_metrics_write(
        path: Path,
        mode: str = "r",
        *args: object,
        **kwargs: object,
    ):
        if path == preexisting and mode == "xb":
            raise OSError("injected second-artifact failure")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_metrics_write)
    with pytest.raises(OSError, match="injected second-artifact failure"):
        save_evaluation(evaluation, results_root=tmp_path)

    assert preexisting.read_text(encoding="utf-8") == "preserve me"
    assert list(metrics_directory.iterdir()) == [preexisting]
    assert list((tmp_path / "plots").iterdir()) == []
