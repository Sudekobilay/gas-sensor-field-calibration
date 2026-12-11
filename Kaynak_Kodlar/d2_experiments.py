"""Shared, failure-isolated runner for the six canonical D2 models."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from .data.d2_protocol import (
    D2_EMBARGO_HOURS,
    D2_FEATURE_COLUMNS,
    D2_IMPUTATION_STRATEGY,
    D2_SCALING,
    D2_TARGET,
    D2_TEST_END,
    D2_TRAIN_END,
    D2_TRAIN_START,
    D2_VALIDATION_END,
)
from .evaluation import EvaluationResult, evaluate_model, save_evaluation
from .models import MLP, LinearRegression
from .models.rbf import RBFRegressor
from .pipeline import PipelineResult, run_d2_pipeline
from .recurrent_pipeline import fit_window_gru, fit_window_lstm
from .sequence_pipeline import SequencePipelineResult, run_d2_sequence_pipeline
from .training import MLPLMTrainer, TorchTrainer


@dataclass(frozen=True)
class D2RunReport:
    """Completed evaluations, failures and aggregate metrics for one run."""

    run_id: str
    evaluations: tuple[EvaluationResult, ...]
    failures: pd.DataFrame
    comparison: pd.DataFrame
    output_directory: Path


def _validate_seeds(seeds: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if not isinstance(seeds, (tuple, list)) or not seeds:
        raise ValueError("seeds must be a non-empty list or tuple supplied by the caller")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise TypeError("every seed must be an integer")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates")
    return tuple(seeds)


def _trainer(seed: int, settings: dict[str, Any] | None = None) -> TorchTrainer:
    options = {
        "optimizer": "adam", "learning_rate": 0.001, "epochs": 500,
        "batch_size": 64, "patience": 30, "min_delta": 0.0,
    }
    if settings:
        options.update(settings)
    return TorchTrainer(seed=seed, **options)


def _metric_row(evaluation: EvaluationResult) -> dict[str, object]:
    row = evaluation.metrics.iloc[0].to_dict()
    model_config = evaluation.configuration.get("model", {})
    parameters = model_config.get("parameters", {}) if isinstance(model_config, dict) else {}
    trainer_name = parameters.get("trainer_class") if isinstance(parameters, dict) else None
    display_name = "MLP-LM" if trainer_name == "MLPLMTrainer" else evaluation.model_name
    row.update(seed=evaluation.seed, model=display_name)
    return row


def _record_run_metadata(
    evaluation: EvaluationResult, *, seed: int, elapsed: float,
    split_metadata: dict[str, object],
    preprocessing_metadata: dict[str, object],
    run_metadata: dict[str, object] | None = None,
) -> EvaluationResult:
    configuration = dict(evaluation.configuration)
    configuration["seed"] = seed
    configuration["training_time"] = elapsed
    configuration["split"] = split_metadata
    configuration["preprocessing"] = preprocessing_metadata
    if run_metadata:
        configuration.update(run_metadata)
    metrics = evaluation.metrics
    metrics.loc[:, "seed"] = seed
    metrics.loc[:, "training_time"] = elapsed
    return replace(
        evaluation,
        seed=seed,
        training_time=elapsed,
        metrics=metrics,
        configuration=configuration,
    )


def _aggregate(evaluations: list[EvaluationResult]) -> pd.DataFrame:
    if not evaluations:
        return pd.DataFrame()
    frame = pd.DataFrame([_metric_row(value) for value in evaluations])
    metric_names = [name for name in ("mae", "mse", "rmse", "r2", "bias", "spearman", "mre", "std_re", "mape", "training_time") if name in frame]
    grouped = frame.groupby("model", sort=True)[metric_names].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped["seed_count"] = frame.groupby("model", sort=True)["seed"].nunique()
    return grouped.reset_index()


def _canonical_split_metadata() -> dict[str, object]:
    return {
        "train_start": D2_TRAIN_START.isoformat(),
        "train_end": D2_TRAIN_END.isoformat(),
        "validation_start": (D2_TRAIN_END + timedelta(hours=D2_EMBARGO_HOURS)).isoformat(),
        "validation_end": D2_VALIDATION_END.isoformat(),
        "test_start": (D2_VALIDATION_END + timedelta(hours=D2_EMBARGO_HOURS)).isoformat(),
        "test_end": D2_TEST_END.isoformat(),
        "embargo_hours": D2_EMBARGO_HOURS,
    }


def _verify_common(evaluations: list[EvaluationResult]) -> None:
    if len(evaluations) < 2:
        return
    reference = evaluations[0]
    for current in evaluations[1:]:
        if current.target_column != reference.target_column:
            raise ValueError("D2 target mismatch between model results")
        if current.feature_columns != reference.feature_columns:
            raise ValueError("D2 ordered feature mismatch between model results")
        if current.timestamp != reference.timestamp:
            raise ValueError("D2 test timestamp mismatch between model results")
        if current.observation_id != reference.observation_id:
            raise ValueError("D2 observation ID mismatch between model results")
        if not np.array_equal(current.y_true, reference.y_true):
            raise ValueError("D2 y_true mismatch between model results")
        left_config, right_config = current.configuration, reference.configuration
        left_target = left_config.get("target", {})
        right_target = right_config.get("target", {})
        left_split, right_split = left_config.get("split", {}), right_config.get("split", {})
        if not isinstance(left_split, dict) or not isinstance(right_split, dict):
            raise ValueError("D2 split metadata is missing or malformed")
        split_keys = ("train_start", "train_end", "validation_start", "validation_end", "test_start", "test_end", "embargo_hours")
        if any(left_split.get(key) != right_split.get(key) for key in split_keys):
            raise ValueError("D2 split boundaries or embargo mismatch between model results")
        left_pre, right_pre = left_config.get("preprocessing", {}), right_config.get("preprocessing", {})
        if not isinstance(left_pre, dict) or not isinstance(right_pre, dict):
            raise ValueError("D2 preprocessing metadata is missing or malformed")
        if (left_pre.get("imputation_strategy"), left_pre.get("scaling")) != (right_pre.get("imputation_strategy"), right_pre.get("scaling")):
            raise ValueError("D2 preprocessing configuration mismatch between model results")
        if left_pre.get("fit_partition") not in {"train", "target-valid train timestamps only"} or right_pre.get("fit_partition") not in {"train", "target-valid train timestamps only"}:
            raise ValueError("D2 preprocessing must be fit on training data only")
        if not isinstance(left_target, dict) or not isinstance(right_target, dict) or left_target.get("column") != right_target.get("column") or left_target.get("unit") != right_target.get("unit"):
            raise ValueError("D2 target metadata mismatch between model results")
        left = left_config.get("source_file")
        right = right_config.get("source_file")
        if left != right:
            raise ValueError("D2 source file/hash mismatch between model results")
        if not isinstance(left, dict) or not isinstance(left.get("sha256"), str):
            raise ValueError("D2 source file hash metadata is missing")


def run_d2_experiments(
    *,
    seeds: tuple[int, ...] | list[int],
    run_id: str,
    results_root: str | Path,
    data_path: str | Path | None = None,
    pointwise_pipeline: PipelineResult | None = None,
    sequence_pipeline: SequencePipelineResult | None = None,
    mlp_settings: dict[str, Any] | None = None,
    mlp_lm_settings: dict[str, Any] | None = None,
    recurrent_settings: dict[str, Any] | None = None,
    split_metadata_override: dict[str, object] | None = None,
    run_metadata: dict[str, object] | None = None,
) -> D2RunReport:
    """Run all six models for caller-specified seeds; preserve each outcome.

    Optional prebuilt pipeline results support deterministic small-data tests.
    The default path prepares each D2 pipeline once. Existing output directories
    are rejected, and each model/seed evaluation uses the exclusive saver.
    """
    seed_values = _validate_seeds(seeds)
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,44}", run_id):
        raise ValueError("run_id must be a safe 1-45 character identifier")
    output = Path(results_root) / run_id
    output.mkdir(parents=True, exist_ok=False)
    failures: list[dict[str, object]] = []
    try:
        pointwise = pointwise_pipeline or run_d2_pipeline(path=data_path)
    except Exception as error:
        for seed in seed_values:
            for name in ("LinearRegression", "MLP", "MLP-LM", "RBF"):
                failures.append({"model": name, "seed": seed, "stage": "pointwise_pipeline", "error_type": type(error).__name__, "error": str(error)})
        pointwise = None
    try:
        sequence = sequence_pipeline or run_d2_sequence_pipeline(path=data_path)
    except Exception as error:
        for seed in seed_values:
            for name in ("LSTM", "GRU"):
                failures.append({"model": name, "seed": seed, "stage": "sequence_pipeline", "error_type": type(error).__name__, "error": str(error)})
        sequence = None
    (output / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    if pointwise is None or sequence is None:
        comparison = pd.DataFrame()
        comparison.to_csv(output / "comparison.csv", index=False)
        return D2RunReport(run_id, (), pd.DataFrame(failures), comparison, output)
    if pointwise.prepared_dataset.target_column != D2_TARGET or sequence.timeline.target_column != D2_TARGET:
        raise ValueError("D2 pipelines must use the canonical target")
    if tuple(pointwise.prepared_dataset.X.columns) != D2_FEATURE_COLUMNS or tuple(sequence.timeline.feature_columns) != D2_FEATURE_COLUMNS:
        raise ValueError("D2 pipelines must use the canonical ordered features")
    if (pointwise.preprocessor.imputation_strategy, pointwise.preprocessor.scaling) != (D2_IMPUTATION_STRATEGY, D2_SCALING):
        raise ValueError("Pointwise pipeline preprocessing differs from D2 protocol")
    if (sequence.preprocessor.imputation_strategy, sequence.preprocessor.scaling) != (D2_IMPUTATION_STRATEGY, D2_SCALING):
        raise ValueError("Sequence pipeline preprocessing differs from D2 protocol")
    split_metadata = (
        _canonical_split_metadata()
        if split_metadata_override is None
        else dict(split_metadata_override)
    )
    preprocessing_metadata = {
        "imputation_strategy": D2_IMPUTATION_STRATEGY,
        "scaling": D2_SCALING,
        "fit_partition": "target-valid train timestamps only",
    }

    evaluations: list[EvaluationResult] = []
    model_names = ("LinearRegression", "MLP", "MLP-LM", "RBF", "LSTM", "GRU")
    for seed in seed_values:
        for model_name in model_names:
            experiment_id = f"{run_id}_{model_name.lower().replace('-', '')}_seed{seed}"
            stage = "model_construction"
            try:
                if model_name == "LinearRegression":
                    model = LinearRegression()
                    started = perf_counter()
                    stage = "fit"
                    model.fit(pointwise.X_train, pointwise.y_train)
                    elapsed = perf_counter() - started
                    stage = "evaluation"
                    result = evaluate_model(pointwise, model, experiment_id=experiment_id)
                    result = _record_run_metadata(
                        result, seed=seed, elapsed=elapsed,
                        split_metadata=split_metadata,
                        preprocessing_metadata=preprocessing_metadata,
                        run_metadata=run_metadata,
                    )
                elif model_name in {"MLP", "MLP-LM", "RBF"}:
                    if model_name == "MLP":
                        trainer = _trainer(seed, mlp_settings)
                        model = MLP(trainer)
                    elif model_name == "MLP-LM":
                        model = MLP(MLPLMTrainer(seed=seed, **(mlp_lm_settings or {})))
                    else:
                        model = RBFRegressor(seed=seed)
                    started = perf_counter()
                    stage = "fit"
                    model.fit(pointwise.X_train, pointwise.y_train,
                              X_validation=pointwise.X_validation,
                              y_validation=pointwise.y_validation)
                    elapsed = perf_counter() - started
                    stage = "evaluation"
                    result = evaluate_model(pointwise, model, experiment_id=experiment_id)
                    result = _record_run_metadata(
                        result, seed=seed, elapsed=elapsed,
                        split_metadata=split_metadata,
                        preprocessing_metadata=preprocessing_metadata,
                        run_metadata=run_metadata,
                    )
                else:
                    trainer = _trainer(seed, recurrent_settings)
                    started = perf_counter()
                    stage = "fit_and_evaluation"
                    fitted = (fit_window_lstm if model_name == "LSTM" else fit_window_gru)(
                        sequence, experiment_id=experiment_id, trainer=trainer
                    )
                    result = fitted.evaluation
                    result = _record_run_metadata(
                        result, seed=seed,
                        elapsed=float(result.training_time or (perf_counter() - started)),
                        split_metadata=split_metadata,
                        preprocessing_metadata=preprocessing_metadata,
                        run_metadata=run_metadata,
                    )
                _verify_common(evaluations + [result])
                stage = "recording"
                save_evaluation(result, results_root=output / "artifacts")
                evaluations.append(result)
            except Exception as error:
                failures.append({"model": model_name, "seed": seed, "stage": stage,
                                 "experiment_id": experiment_id,
                                 "error_type": type(error).__name__, "error": str(error)})
                (output / "failures.json").write_text(
                    json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
                )

    _verify_common(evaluations)
    comparison = _aggregate(evaluations)
    comparison.to_csv(output / "comparison.csv", index=False)
    seed_note = (
        f"Seed(ler): {', '.join(map(str, seed_values))}. "
        + (
            "Tek seed kullanıldı; her model için ortalama tek koşu değeridir ve seedler arası standart sapma hesaplanamaz (NaN)."
            if len(seed_values) == 1
            else "Ortalama ve örnek standart sapma seed koşuları üzerinden hesaplanmıştır."
        )
    )
    (output / "summary.md").write_text(
        "# D2 UCI model karşılaştırması\n\n"
        f"{seed_note}\n\n"
        "Karşılaştırma tablosu `comparison.csv` dosyasındadır. MAE/MSE/RMSE ve Bias hedef birimi µg/m³ (MSE: (µg/m³)²); MRE işaretli göreli hatadır, MAPE yüzde cinsindedir. Test seti ortak observation ID/timestamp/y_true sırasıyla doğrulanmıştır.\n",
        encoding="utf-8",
    )
    (output / "failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return D2RunReport(run_id, tuple(evaluations), pd.DataFrame(failures), comparison, output)
