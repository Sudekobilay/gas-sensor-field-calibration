"""Contract tests for shared D2 experiment orchestration helpers."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from Kaynak_Kodlar import d2_experiments as runner
from Kaynak_Kodlar.d2_experiments import (
    _aggregate,
    _validate_seeds,
    _verify_common,
)
from Kaynak_Kodlar.data.d2_protocol import D2_FEATURE_COLUMNS, D2_TARGET
from Kaynak_Kodlar.evaluation import evaluate_predictions


def _evaluation(*, timestamps=None, ids=None, y_true=None, seed=1):
    if timestamps is None:
        timestamps = pd.date_range("2020-01-01", periods=3, freq="h")
    if ids is None:
        ids = ("a", "b", "c")
    y_true = np.asarray(y_true if y_true is not None else [1.0, 2.0, 3.0])
    result = evaluate_predictions(
        y_true,
        y_true + seed * 0.1,
        timestamps=timestamps,
        observation_ids=ids,
        target="C6H6(GT)",
        model_name="MLP",
        feature_columns=("f1", "f2"),
        seed=seed,
        configuration={"source_file": {"repository_relative_path": "x.xlsx", "sha256": "a" * 64}},
        source_file={"repository_relative_path": "x.xlsx", "sha256": "a" * 64},
    )
    configuration = dict(result.configuration)
    configuration.update(
        split=runner._canonical_split_metadata(),
        preprocessing={
            "imputation_strategy": "mean", "scaling": "standard",
            "fit_partition": "target-valid train timestamps only",
        },
    )
    return replace(result, configuration=configuration)


def test_seed_values_are_explicit_and_validated() -> None:
    assert _validate_seeds([11, 23]) == (11, 23)
    with pytest.raises(ValueError, match="caller"):
        _validate_seeds([])
    with pytest.raises(ValueError, match="duplicates"):
        _validate_seeds([42, 42])


def test_common_test_verification_rejects_timestamp_id_and_target_mismatch() -> None:
    reference = _evaluation()
    _verify_common([reference, _evaluation(seed=2)])
    with pytest.raises(ValueError, match="timestamp"):
        _verify_common([reference, _evaluation(timestamps=pd.date_range("2020-02-01", periods=3, freq="h"))])
    with pytest.raises(ValueError, match="observation ID"):
        _verify_common([reference, _evaluation(ids=("a", "c", "b"))])
    with pytest.raises(ValueError, match="y_true"):
        _verify_common([reference, _evaluation(y_true=[1.0, 2.1, 3.0])])
    changed_config = dict(reference.configuration)
    changed_config["split"] = {**changed_config["split"], "embargo_hours": 24}
    with pytest.raises(ValueError, match="split boundaries"):
        _verify_common([reference, replace(_evaluation(seed=2), configuration=changed_config)])
    changed_config = dict(reference.configuration)
    changed_config["preprocessing"] = {**changed_config["preprocessing"], "scaling": None}
    with pytest.raises(ValueError, match="preprocessing configuration"):
        _verify_common([reference, replace(_evaluation(seed=2), configuration=changed_config)])
    changed_config = dict(reference.configuration)
    changed_config["source_file"] = {"repository_relative_path": "x.xlsx", "sha256": "c" * 64}
    with pytest.raises(ValueError, match="source file/hash"):
        _verify_common([reference, replace(_evaluation(seed=2), configuration=changed_config)])


def test_aggregate_calculates_mean_and_sample_standard_deviation() -> None:
    table = _aggregate([_evaluation(seed=1), _evaluation(seed=3)])
    assert "MLP" in table["model"].tolist()
    assert table.loc[0, "mae_mean"] == pytest.approx(0.2)
    assert table.loc[0, "mae_std"] > 0
    assert table.loc[0, "seed_count"] == 2


def test_runner_connects_six_models_isolates_failure_and_writes_records(
    monkeypatch, tmp_path: Path
) -> None:
    class FakeModel:
        def __init__(self, trainer=None, **_kwargs):
            self.trainer = trainer

        def fit(self, *_args, **_kwargs):
            if isinstance(self.trainer, runner.TorchTrainer) and self.trainer.seed == 7:
                raise RuntimeError("synthetic fit failure")

    class FakeRBF:
        def __init__(self, seed):
            self.seed = seed

        def fit(self, *_args, **_kwargs):
            pass

    y = np.array([1.0, 2.0, 3.0])
    timestamps = pd.date_range("2020-01-01", periods=3, freq="h")
    ids = ("one", "two", "three")
    source = {"repository_relative_path": "synthetic.xlsx", "sha256": "b" * 64}
    config = {
        "source_file": source,
        "target": {"column": D2_TARGET, "unit": "ug/m3"},
        "split": runner._canonical_split_metadata(),
        "preprocessing": {
            "imputation_strategy": "mean", "scaling": "standard",
            "fit_partition": "target-valid train timestamps only",
        },
    }

    def evaluation(model_name, experiment_id, seed):
        result = evaluate_predictions(
            y, y + 0.1, timestamps=timestamps, observation_ids=ids,
            target=D2_TARGET, model_name=model_name,
            feature_columns=D2_FEATURE_COLUMNS, experiment_id=experiment_id,
            seed=seed, configuration=config, source_file=source,
            target_unit="ug/m3",
        )
        result_config = dict(result.configuration)
        result_config.update(
            split=runner._canonical_split_metadata(),
            preprocessing={
                "imputation_strategy": "mean", "scaling": "standard",
                "fit_partition": "target-valid train timestamps only",
            },
        )
        return replace(result, configuration=result_config)

    class FakeMLM(FakeModel):
        def fit(self, *_args, **_kwargs):
            if isinstance(self.trainer, runner.TorchTrainer) and self.trainer.seed == 7:
                raise RuntimeError("synthetic fit failure")

    monkeypatch.setattr(runner, "LinearRegression", FakeModel)
    monkeypatch.setattr(runner, "MLP", FakeMLM)
    monkeypatch.setattr(runner, "RBFRegressor", FakeRBF)
    monkeypatch.setattr(
        runner, "evaluate_model",
        lambda _pipeline, model, experiment_id: evaluation(
            "LinearRegression" if isinstance(model, FakeModel) and model.trainer is None
            else "RBF" if isinstance(model, FakeRBF)
            else "MLP", experiment_id, 7,
        ),
    )
    monkeypatch.setattr(
        runner, "fit_window_lstm",
        lambda _result, experiment_id, trainer: SimpleNamespace(
            evaluation=evaluation("LSTM", experiment_id, trainer.seed)
        ),
    )
    monkeypatch.setattr(
        runner, "fit_window_gru",
        lambda _result, experiment_id, trainer: SimpleNamespace(
            evaluation=evaluation("GRU", experiment_id, trainer.seed)
        ),
    )
    saved = []

    def fake_save(result, *, results_root):
        path = Path(results_root) / f"{result.experiment_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        saved.append(path)
        return {"configuration": path}

    monkeypatch.setattr(runner, "save_evaluation", fake_save)
    pointwise = SimpleNamespace(
        prepared_dataset=SimpleNamespace(target_column=D2_TARGET, X=pd.DataFrame(columns=D2_FEATURE_COLUMNS)),
        preprocessor=SimpleNamespace(imputation_strategy="mean", scaling="standard"),
        X_train=pd.DataFrame([[1.0] * 6], columns=D2_FEATURE_COLUMNS),
        y_train=pd.Series([1.0]), X_validation=pd.DataFrame([[1.0] * 6], columns=D2_FEATURE_COLUMNS),
        y_validation=pd.Series([1.0]),
    )
    sequence = SimpleNamespace(
        timeline=SimpleNamespace(target_column=D2_TARGET, feature_columns=D2_FEATURE_COLUMNS),
        preprocessor=SimpleNamespace(imputation_strategy="mean", scaling="standard"),
    )

    report = runner.run_d2_experiments(
        seeds=[7], run_id="synthetic-run", results_root=tmp_path,
        pointwise_pipeline=pointwise, sequence_pipeline=sequence,
    )
    assert len(report.evaluations) == 5
    assert set(report.failures["model"]) == {"MLP"}
    assert report.failures.iloc[0]["stage"] == "fit"
    assert len(saved) == 5
    assert (report.output_directory / "failures.json").is_file()
    assert (report.output_directory / "comparison.csv").is_file()
    _verify_common(list(report.evaluations))
