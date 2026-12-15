"""Read-only API helpers for persisted project experiment results."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "Deney_Sonuclari"
SUPPLEMENTARY_ROOT = RESULTS_ROOT / "Ek_Deneyler"

# Display names for the model slugs used in D2 artifact file names.
MODEL_SLUGS = {
    "linearregression": "LinearRegression",
    "mlp": "MLP",
    "mlplm": "MLP-LM",
    "rbf": "RBFRegressor",
    "lstm": "LSTM",
    "gru": "GRU",
}

# Values reported by De Vito et al. (2008) for the 8-month, 3-fold CV benzene
# experiment (see Arastirma/02_Makale_2008_Incelemesi.md, section 6.1).
PAPER_REFERENCE = {
    "source": "De Vito et al. (2008), 8 aylık eğitim, 3 katlı çapraz doğrulama",
    "mae": 0.0337,
    "mse": 0.000910,
    "mre": 0.0069,
    "std_re": 0.0891,
    "scc": 0.9998,
    "unit": "µg/m³",
}


def _run_sort_key(path: Path) -> tuple[str, str]:
    """Order runs by the YYYYMMDD stamp in their name, then by name.

    File modification times change when a repository is cloned, so they are
    not used; the date written into the run identifier is stable.
    """
    stamps = re.findall(r"(20\d{6})", path.name)
    return (stamps[-1] if stamps else "", path.name)


def _json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    frame = frame.astype(object).where(pd.notna(frame), None)
    return frame.to_dict(orient="records")


def list_experiments() -> dict[str, list[str]]:
    """Return completed D2, D3 and D4 result run IDs, oldest to newest."""
    groups = {
        "D2": RESULTS_ROOT / "D2_Ortak",
        "D3": RESULTS_ROOT / "D3_Tegitim_Suresi",
        "D4": RESULTS_ROOT / "D4_Aylik_Performans",
    }
    return {
        key: [
            p.name
            for p in sorted(
                (p for p in path.iterdir() if p.is_dir() and _has_results(p)),
                key=_run_sort_key,
            )
        ]
        if path.exists()
        else []
        for key, path in groups.items()
    }


def _has_results(run: Path) -> bool:
    """A run is complete when it has a comparison or monthly table."""
    if (run / "comparison.csv").is_file() or (run / "monthly_metrics.csv").is_file():
        return True
    return any((child / "comparison.csv").is_file() for child in run.iterdir() if child.is_dir())


def _comparison_csv(path: Path) -> list[dict[str, Any]]:
    """Read comparison.csv; legacy files with a two-row header are flattened."""
    with path.open(encoding="utf-8-sig") as handle:
        handle.readline()
        second = handle.readline()
    if second.startswith(",mean,std"):
        frame = pd.read_csv(path, header=[0, 1], index_col=0)
        frame.columns = [f"{metric}_{stat}" for metric, stat in frame.columns]
        frame = frame.reset_index().rename(columns={frame.index.name or "index": "model"})
        frame = frame.astype(object).where(pd.notna(frame), None)
        return frame.to_dict(orient="records")
    return _csv(path)


def _find_run(group: str, run_id: str | None = None) -> Path:
    allowed = {"D2": "D2_Ortak", "D3": "D3_Tegitim_Suresi", "D4": "D4_Aylik_Performans"}
    if group not in allowed:
        raise ValueError(f"Unknown experiment group: {group}")
    base = RESULTS_ROOT / allowed[group]
    if run_id is not None:
        run = base / run_id
        if not run.is_dir() or run.parent != base:
            raise FileNotFoundError(f"Unknown {group} run: {run_id}")
        return run
    runs = (
        sorted(
            (p for p in base.iterdir() if p.is_dir() and _has_results(p)),
            key=_run_sort_key,
        )
        if base.exists()
        else []
    )
    if not runs:
        raise FileNotFoundError(f"No {group} results found")
    return runs[-1]


def experiment_summary(group: str, run_id: str | None = None) -> dict[str, Any]:
    """Load summary and comparison metrics for one persisted run."""
    run = _find_run(group, run_id)
    result: dict[str, Any] = {"group": group, "run_id": run.name}
    for name in ("summary.md", "report.md"):
        path = run / name
        if path.is_file():
            result["summary"] = path.read_text(encoding="utf-8")
            break
    comparison = run / "comparison.csv"
    if comparison.is_file():
        result["metrics"] = _comparison_csv(comparison)
    elif group == "D3":
        rows: list[dict[str, Any]] = []
        for child in sorted(run.iterdir(), key=lambda p: p.name):
            path = child / "comparison.csv"
            if child.is_dir() and path.is_file():
                rows.extend(_csv(path))
        if rows:
            result["metrics"] = rows
    monthly = run / "monthly_metrics.csv"
    if monthly.is_file():
        result["monthly_performance"] = _csv(monthly)
    if group == "D4" and (run / "monthly_metrics.json").is_file():
        result["monthly_json"] = _json(run / "monthly_metrics.json")
    return result


def training_duration(group: str, run_id: str | None = None) -> list[dict[str, Any]]:
    """Return model training-time data from the run's comparison table."""
    summary = experiment_summary(group, run_id)
    rows = summary.get("metrics", [])
    return [row for row in rows if any("time" in str(k).lower() for k in row)]


def frappe_audit() -> dict[str, Any]:
    """Expose the FRAPPE compatibility decision and audit report read-only."""
    path = RESULTS_ROOT / "FRAPPE_Bagimsiz_Dogrulama" / "frappe_audit_20261211"
    return {
        "decision": _json(path / "independent_validation_decision.json"),
        "compatibility": _csv(path / "measurement_compatibility.csv"),
        "report": (path / "FRAPPE_BAGIMSIZ_DOGRULAMA_RAPORU.md").read_text(encoding="utf-8"),
    }


def d2_predictions(run_id: str | None = None, seed: int = 42) -> dict[str, Any]:
    """Return stored test-set predictions of all D2 models for one seed.

    Rows are aligned on the test timestamp; values are read from the saved
    ``*_predictions.csv`` files and are never recomputed.
    """
    run = _find_run("D2", run_id)
    metrics_dir = run / "artifacts" / "metrics"
    pattern = re.compile(rf"_([a-z]+)_seed{seed}_C6H6-GT_.+_predictions\.csv$")
    merged: pd.DataFrame | None = None
    models: list[str] = []
    for path in sorted(metrics_dir.glob(f"*_seed{seed}_*_predictions.csv")):
        match = pattern.search(path.name)
        if not match or match.group(1) not in MODEL_SLUGS:
            continue
        name = MODEL_SLUGS[match.group(1)]
        frame = pd.read_csv(path, usecols=["timestamp", "actual", "predicted"])
        frame = frame.rename(columns={"predicted": name})
        if merged is None:
            merged = frame
        else:
            if not np.array_equal(merged["actual"].to_numpy(), frame["actual"].to_numpy()):
                raise ValueError(f"Prediction files of run {run.name} are not aligned")
            merged[name] = frame[name].to_numpy()
        models.append(name)
    if merged is None:
        raise FileNotFoundError(f"No predictions for seed {seed} in run {run.name}")
    merged = merged.astype(object).where(pd.notna(merged), None)
    return {
        "group": "D2",
        "run_id": run.name,
        "seed": seed,
        "models": models,
        "unit": "µg/m³",
        "rows": merged.to_dict(orient="records"),
    }


def supplementary_results(run_id: str | None = None) -> dict[str, Any]:
    """Return E1 (target scaling) and D1 (paper-protocol control) summaries."""
    if not SUPPLEMENTARY_ROOT.exists():
        raise FileNotFoundError("No supplementary results found")
    runs = sorted((p for p in SUPPLEMENTARY_ROOT.iterdir() if p.is_dir()), key=_run_sort_key)
    if run_id is not None:
        runs = [p for p in runs if p.name == run_id]
    if not runs:
        raise FileNotFoundError(f"Unknown supplementary run: {run_id}")
    run = runs[-1]
    result: dict[str, Any] = {"run_id": run.name, "paper_reference": PAPER_REFERENCE}
    for key, name in (("e1", "e1_summary.csv"), ("d1", "d1_summary.csv")):
        if (run / name).is_file():
            result[key] = _csv(run / name)
    if (run / "summary.md").is_file():
        result["summary"] = (run / "summary.md").read_text(encoding="utf-8")
    if (run / "config.json").is_file():
        result["config"] = _json(run / "config.json")
    return result


def create_app():
    """Create the optional FastAPI application without import-time dependency."""
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="YZM517 Experiment Results API", version="1.0.0")

    @app.get("/api/experiments")
    def experiments():
        return list_experiments()

    @app.get("/api/experiments/{group}")
    def get_experiment(group: str, run_id: str | None = None):
        try:
            return experiment_summary(group.upper(), run_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/experiments/{group}/training-time")
    def get_training_time(group: str, run_id: str | None = None):
        try:
            return training_duration(group.upper(), run_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/experiments/D2/predictions")
    def get_d2_predictions(run_id: str | None = None, seed: int = 42):
        try:
            return d2_predictions(run_id, seed)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/supplementary")
    def get_supplementary(run_id: str | None = None):
        try:
            return supplementary_results(run_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/frappe")
    def get_frappe():
        try:
            return frappe_audit()
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


def endpoint_payloads() -> dict[str, Any]:
    """Dependency-free equivalent payloads for the documented GET routes."""
    return {
        "GET /api/experiments": list_experiments(),
        "GET /api/experiments/D2": experiment_summary("D2"),
        "GET /api/experiments/D3": experiment_summary("D3"),
        "GET /api/experiments/D4": experiment_summary("D4"),
        "GET /api/experiments/D2/training-time": training_duration("D2"),
        "GET /api/frappe": frappe_audit(),
    }
