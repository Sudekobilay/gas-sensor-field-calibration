"""Read-only API helpers for persisted project experiment results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "Deney_Sonuclari"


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
    """Return available D2, D3 and D4 result run IDs."""
    groups = {
        "D2": RESULTS_ROOT / "D2_Ortak",
        "D3": RESULTS_ROOT / "D3_Tegitim_Suresi",
        "D4": RESULTS_ROOT / "D4_Aylik_Performans",
    }
    return {
        key: sorted(
            (p.name for p in path.iterdir() if p.is_dir()),
            key=lambda name: ((path / name).stat().st_mtime_ns, name),
        )
        if path.exists()
        else []
        for key, path in groups.items()
    }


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
        sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: (p.stat().st_mtime_ns, p.name))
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
        result["metrics"] = _csv(comparison)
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
