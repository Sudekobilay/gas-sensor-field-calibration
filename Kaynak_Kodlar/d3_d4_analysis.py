"""D3 training-window runs and D4 monthly summaries using existing D2 outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .d2_experiments import D2RunReport, run_d2_experiments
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
from .metrics.metrics import calculate_r2, calculate_regression_metrics
from .pipeline import PipelineResult, run_pipeline
from .sequence_pipeline import SequencePipelineResult, run_sequence_pipeline

D3_TRAINING_WEEKS = (1, 2, 4, 8)
D3_MODELS = ("LinearRegression", "MLP", "MLP-LM", "RBF", "LSTM", "GRU")


@dataclass(frozen=True)
class D3RunReport:
    """D3 outcomes for each requested training duration."""

    runs: tuple[D2RunReport, ...]
    failures: pd.DataFrame
    comparison: pd.DataFrame
    output_directory: Path


def training_window_start(weeks: int) -> pd.Timestamp:
    """Return the inclusive start exactly ``weeks`` calendar weeks before D2 end."""
    if isinstance(weeks, bool) or weeks not in D3_TRAINING_WEEKS:
        raise ValueError(f"weeks must be one of {D3_TRAINING_WEEKS}")
    start = pd.Timestamp(D2_TRAIN_END - timedelta(weeks=weeks))
    if start < pd.Timestamp(D2_TRAIN_START):
        raise ValueError("D3 training window starts before the D2 data range")
    return start


def _split_metadata(train_start: pd.Timestamp) -> dict[str, object]:
    return {
        "train_start": train_start.isoformat(),
        "train_end": D2_TRAIN_END.isoformat(),
        "validation_start": (D2_TRAIN_END + timedelta(hours=D2_EMBARGO_HOURS)).isoformat(),
        "validation_end": D2_VALIDATION_END.isoformat(),
        "test_start": (D2_VALIDATION_END + timedelta(hours=D2_EMBARGO_HOURS)).isoformat(),
        "test_end": D2_TEST_END.isoformat(),
        "embargo_hours": D2_EMBARGO_HOURS,
    }


def _read_pipeline_pair(
    weeks: int, data_path: str | Path | None
) -> tuple[PipelineResult, SequencePipelineResult, pd.Timestamp]:
    start = training_window_start(weeks)
    pointwise = run_pipeline(
        target_column=D2_TARGET,
        feature_columns=D2_FEATURE_COLUMNS,
        train_end=D2_TRAIN_END,
        validation_end=D2_VALIDATION_END,
        imputation_strategy=D2_IMPUTATION_STRATEGY,
        embargo_hours=D2_EMBARGO_HOURS,
        scaling=D2_SCALING,
        start_timestamp=start,
        end_timestamp_exclusive=D2_TEST_END,
        path=data_path,
    )
    sequence = run_sequence_pipeline(
        train_end=D2_TRAIN_END,
        validation_end=D2_VALIDATION_END,
        target_column=D2_TARGET,
        feature_columns=D2_FEATURE_COLUMNS,
        imputation_strategy=D2_IMPUTATION_STRATEGY,
        embargo_hours=D2_EMBARGO_HOURS,
        scaling=D2_SCALING,
        fit_target_valid_only=True,
        start_timestamp=start,
        end_timestamp_exclusive=D2_TEST_END,
        path=data_path,
    )
    if len(pointwise.y_train) != int(sequence.split.train.y.notna().sum()):
        raise ValueError("D3 pointwise and sequence preprocessing fit scopes differ")
    # Sequence X retains missing-target rows; pointwise keeps valid targets only.
    valid_sequence_test = sequence.split.test.X.index[sequence.split.test.y.notna()]
    if pointwise.X_test.index.tolist() != valid_sequence_test.tolist():
        raise ValueError("D3 pointwise and sequence test target rows differ")
    return pointwise, sequence, start


def _verify_across_durations(reference: Any, candidate: Any) -> None:
    if (
        reference.target_column != candidate.target_column
        or reference.feature_columns != candidate.feature_columns
        or reference.timestamp != candidate.timestamp
        or reference.observation_id != candidate.observation_id
        or not np.array_equal(reference.y_true, candidate.y_true)
    ):
        raise ValueError("D3 durations do not share identical test observations")
    ref_config, cur_config = reference.configuration, candidate.configuration
    for key in ("test_start", "test_end", "validation_start", "validation_end", "embargo_hours"):
        if ref_config["split"].get(key) != cur_config["split"].get(key):
            raise ValueError("D3 validation/test split differs across training durations")
    if ref_config.get("source_file") != cur_config.get("source_file"):
        raise ValueError("D3 source file/hash differs across training durations")


def run_d3_experiments(
    *,
    seed: int,
    results_root: str | Path,
    run_prefix: str,
    data_path: str | Path | None = None,
    mlp_settings: dict[str, Any] | None = None,
    mlp_lm_settings: dict[str, Any] | None = None,
    recurrent_settings: dict[str, Any] | None = None,
) -> D3RunReport:
    """Run 1/2/4/8-week D3 cohorts through the established D2 model runner."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not run_prefix or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in run_prefix):
        raise ValueError("run_prefix contains unsupported characters")
    root = Path(results_root)
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=False, exist_ok=False)
    reports: list[D2RunReport] = []
    failures: list[dict[str, object]] = []
    aggregate_rows: list[pd.DataFrame] = []
    reference_evaluation = None

    for weeks in D3_TRAINING_WEEKS:
        run_id = f"{run_prefix}_{weeks}w"
        start = training_window_start(weeks)
        try:
            pointwise, sequence, start = _read_pipeline_pair(weeks, data_path)
        except Exception as error:
            failures.append({"weeks": weeks, "model": "all", "stage": "pipeline_preparation", "error_type": type(error).__name__, "error": str(error)})
            continue

        training_metadata = {
            "d3_training_window": {
                "calendar_weeks": weeks,
                "start_inclusive": start.isoformat(),
                "end_exclusive": D2_TRAIN_END.isoformat(),
                "pointwise_train_rows": len(pointwise.y_train),
                "pointwise_train_valid_targets": int(pointwise.y_train.notna().sum()),
                "sequence_train_timeline_rows": sequence.split.train.rows,
                "sequence_train_valid_targets": int(sequence.split.train.y.notna().sum()),
                "sequence_train_L6_windows": sequence.train_sequences[6].sample_count,
                "validation_valid_targets": int(pointwise.y_validation.notna().sum()),
                "test_valid_targets": int(pointwise.y_test.notna().sum()),
            }
        }
        try:
            report = run_d2_experiments(
                seeds=[seed],
                run_id=run_id,
                results_root=root,
                data_path=data_path,
                pointwise_pipeline=pointwise,
                sequence_pipeline=sequence,
                mlp_settings=mlp_settings,
                mlp_lm_settings=mlp_lm_settings,
                recurrent_settings=recurrent_settings,
                split_metadata_override=_split_metadata(start),
                run_metadata=training_metadata,
            )
            reports.append(report)
            if not report.failures.empty:
                for record in report.failures.to_dict(orient="records"):
                    failures.append({"weeks": weeks, **record})
            if not report.comparison.empty:
                rows = report.comparison.copy()
                rows.insert(0, "calendar_weeks", weeks)
                rows.insert(1, "train_target_count", training_metadata["d3_training_window"]["pointwise_train_valid_targets"])
                rows.insert(2, "train_timeline_rows", training_metadata["d3_training_window"]["sequence_train_timeline_rows"])
                rows.insert(3, "run_id", run_id)
                aggregate_rows.append(rows)
            for evaluation in report.evaluations:
                if reference_evaluation is None:
                    reference_evaluation = evaluation
                else:
                    _verify_across_durations(reference_evaluation, evaluation)
        except Exception as error:
            failures.append({"weeks": weeks, "model": "all", "stage": "runner_or_common_test_validation", "error_type": type(error).__name__, "error": str(error)})

        (root / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")

    comparison = pd.concat(aggregate_rows, ignore_index=True) if aggregate_rows else pd.DataFrame()
    comparison.to_csv(root / "comparison.csv", index=False)
    (root / "failures.json").write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = [
        "# D3 — Eğitim süresi etkisi",
        "",
        f"Seed: {seed}. Dört süre için test dönemi ve ortak test gözlemleri sabit tutulmuştur.",
        "Dönemler arasında eğitim verisi yalnızca başlangıç tarihi açısından değişir; validation/test ve 48 saat embargo sabittir.",
        "Ayrıntılar her koşunun `artifacts/metrics/*_config.json` yapılandırmasındaki `d3_training_window` alanındadır.",
        f"Başarıyla oluşturulan koşu: {len(reports)} / {len(D3_TRAINING_WEEKS)}; hata kaydı: {len(failures)}.",
        "Tek seed bulunduğundan koşular arası seed varyansı hesaplanmamıştır.",
    ]
    (root / "summary.md").write_text("\n\n".join(summary) + "\n", encoding="utf-8")
    return D3RunReport(tuple(reports), pd.DataFrame(failures), comparison, root)


def calculate_monthly_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate D4 metrics from one aligned model prediction frame."""
    required = {"timestamp", "actual", "predicted"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"Prediction rows are missing columns: {sorted(required - set(predictions.columns))}")
    frame = predictions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    if frame["timestamp"].duplicated().any():
        raise ValueError("D4 prediction timestamps must be unique")
    frame = frame.sort_values("timestamp", kind="stable")
    rows: list[dict[str, object]] = []
    for period, group in frame.groupby(frame["timestamp"].dt.to_period("M"), sort=True):
        y_true = group["actual"].to_numpy(dtype=np.float64)
        y_pred = group["predicted"].to_numpy(dtype=np.float64)
        metrics = calculate_regression_metrics(y_true, y_pred)
        try:
            r2 = calculate_r2(y_true, y_pred)
        except ValueError:
            r2 = float("nan")
        rows.append({"month": str(period), "sample_count": len(group), **metrics, "r2": r2})
    return pd.DataFrame(rows, columns=("month", "sample_count", "mae", "rmse", "r2", "bias", "mse"))


def analyze_d4_monthly(
    *,
    d2_run_directory: str | Path,
    output_directory: str | Path,
) -> pd.DataFrame:
    """Read, strictly align, and summarize all six existing D2 prediction files."""
    source_dir = Path(d2_run_directory) / "artifacts" / "metrics"
    output = Path(output_directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    configs = sorted(source_dir.glob("*_config.json"))
    if len(configs) != 6:
        raise ValueError(f"D4 requires six existing D2 configurations; found {len(configs)}")
    all_models: dict[str, pd.DataFrame] = {}
    reference: pd.DataFrame | None = None
    source_metadata: dict[str, object] | None = None
    config_read_notes: list[str] = []
    for config_path in configs:
        config_text = config_path.read_text(encoding="utf-8")
        try:
            config = json.loads(config_text)
        except json.JSONDecodeError:
            # One prior MLP-LM record ends in a literal escaped newline, after
            # an otherwise complete JSON object. Read it without altering it.
            repaired_text = config_text.rstrip()
            while repaired_text.endswith(r"\n"):
                repaired_text = repaired_text[:-2].rstrip()
            if repaired_text == config_text.rstrip():
                raise
            config = json.loads(repaired_text)
            config_read_notes.append(f"Read-only parse normalized trailing literal \\n in {config_path.name}; source record was not changed.")
        name = config_path.name.lower()
        if "_linearregression_" in name:
            model_name = "LinearRegression"
        elif "_mlplm_" in name:
            model_name = "MLP-LM"
        elif "_mlp_" in name:
            model_name = "MLP"
        elif "_rbf_" in name:
            model_name = "RBF"
        elif "_lstm_" in name:
            model_name = "LSTM"
        elif "_gru_" in name:
            model_name = "GRU"
        else:
            raise ValueError(f"Cannot identify D2 model for {config_path.name}")
        if model_name in all_models:
            raise ValueError(f"Duplicate D2 model configuration for {model_name}")
        if config.get("target", {}).get("column") != D2_TARGET:
            raise ValueError(f"D2 target mismatch in {config_path.name}")
        if tuple(config.get("features", ())) != D2_FEATURE_COLUMNS:
            raise ValueError(f"D2 ordered features mismatch in {config_path.name}")
        if source_metadata is None:
            source_metadata = config.get("source_file")
        elif source_metadata != config.get("source_file"):
            raise ValueError("D2 source file/hash differs across model configurations")
        prediction_path = config_path.with_name(config_path.name.replace("_config.json", "_predictions.csv"))
        predictions = pd.read_csv(prediction_path)
        required = {"timestamp", "observation_id", "actual", "predicted"}
        if not required.issubset(predictions.columns):
            raise ValueError(f"Prediction file {prediction_path.name} lacks required columns")
        if reference is None:
            reference = predictions
        else:
            for column in ("timestamp", "observation_id", "actual"):
                if not predictions[column].equals(reference[column]):
                    raise ValueError(f"D2 prediction mismatch in {model_name}: {column}")
        monthly = calculate_monthly_metrics(predictions)
        monthly.insert(0, "model", model_name)
        all_models[model_name] = monthly
    if set(all_models) != set(D3_MODELS):
        raise ValueError(f"D4 model set incomplete: {sorted(all_models)}")
    combined = pd.concat([all_models[name] for name in D3_MODELS], ignore_index=True)
    combined.to_csv(output / "monthly_metrics.csv", index=False)
    json_records = combined.astype(object).where(pd.notna(combined), None).to_dict(orient="records")
    (output / "monthly_metrics.json").write_text(
        json.dumps({"source_run": str(Path(d2_run_directory)), "source_file": source_metadata,
                    "target": D2_TARGET, "metrics": json_records},
                   ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (output / "report.md").write_text(
        "# D4 — Aylık test dönemi performansı\n\n"
        "Aylık metrikler mevcut D2 tahmin CSV'lerinden yeniden hesaplandı; tahminler aylara göre hizalanmadan önce timestamp, observation ID ve gerçek hedef sıraları model bazında birebir doğrulandı.\n\n"
        "MAE/RMSE hedef birimi µg/m³, Bias = ortalama(tahmin − gerçek) µg/m³, R² boyutsuzdur. Aylar arası değişim mevsimsellik, ortam koşulları, veri dağılımı ve ölçüm sistemi etkileşimleriyle ilişkili olabilir; tek başına sensör yaşlanmasının kanıtı değildir.\n\n"
        "Grafik üretimine uygun uzun format `monthly_metrics.csv` dosyasındadır. Kaynak D2 kayıtları değiştirilmemiştir.\n\n"
        + ("Kaynak yapılandırma okuma notu: " + " ".join(config_read_notes) + "\n" if config_read_notes else ""),
        encoding="utf-8",
    )
    return combined
