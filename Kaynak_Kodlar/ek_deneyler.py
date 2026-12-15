"""Supplementary experiments E1 (target scaling) and D1 (paper-protocol control).

E1 — Does a simple output-side fix reduce the systematic NN overprediction
seen in D2? Each pointwise model is trained on the standardized target
(mean/std from the training partition only), predictions are mapped back to
µg/m³ and negative concentrations are clipped to 0. The D2 split, features
and preprocessing are unchanged, so results are directly comparable with D2.

D1 — Why does De Vito et al. (2008) report MAE ≈ 0.03 µg/m³ while D2 gives
≈ 2 µg/m³? A 2×2 control design separates two factors:

* inputs: with PT08.S2(NMHC) (7 inputs, as in the paper's 7-X-1 network) or
  without it (6 inputs, the D2 safe set);
* evaluation: random 3-fold cross-validation inside the ~8-month training
  period (paper-like) or the chronological D2 test period with 48 h embargo.

The network follows the paper: one hidden layer of 5 tanh neurons, trained
with full-batch RPROP and early stopping. Linear Regression is run under the
same four conditions as a reference. D1 rows that include PT08.S2 or random
CV are CONTROL results: they illustrate leakage/optimism and are not valid
estimates of field calibration performance.

Run from the repository root::

    python -m Kaynak_Kodlar.ek_deneyler --run-id ek_20261215
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .d2_experiments import _trainer
from .data.d2_protocol import (
    D2_EMBARGO_HOURS,
    D2_FEATURE_COLUMNS,
    D2_TARGET,
    D2_TEST_END,
    D2_TRAIN_END,
    D2_TRAIN_START,
    D2_VALIDATION_END,
)
from .metrics.metrics import (
    calculate_r2,
    calculate_regression_metrics,
    calculate_relative_metrics,
    calculate_spearman,
)
from .models import MLP, LinearRegression
from .models.rbf import RBFRegressor
from .pipeline import PipelineResult, run_d2_pipeline, run_pipeline
from .training import TorchTrainer

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "Deney_Sonuclari" / "Ek_Deneyler"
S2_FEATURES: tuple[str, ...] = (
    "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)",
    "PT08.S5(O3)", "T", "RH",
)
DEFAULT_SEEDS: tuple[int, ...] = (42, 1, 2, 3, 4)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """All project metrics for one prediction vector (units: µg/m³)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    row = calculate_regression_metrics(y_true, y_pred)
    row["r2"] = calculate_r2(y_true, y_pred)
    row["spearman"] = calculate_spearman(y_true, y_pred)
    row.update(calculate_relative_metrics(y_true, y_pred))
    row["negative_prediction_share"] = float(np.mean(y_pred < 0))
    return row


class TargetScaled:
    """Wrap a regressor: fit on standardized y, predict in original units.

    The target mean/std come from the training targets only. ``clip_at_zero``
    maps physically impossible negative concentrations to 0 after inversion.
    """

    def __init__(self, model, *, scale_target: bool = True, clip_at_zero: bool = True):
        self.model = model
        self.scale_target = scale_target
        self.clip_at_zero = clip_at_zero
        self.mean_ = 0.0
        self.std_ = 1.0

    def fit(self, X, y, *, X_validation=None, y_validation=None):
        if self.scale_target:
            self.mean_ = float(np.mean(y))
            self.std_ = float(np.std(y))
        y_s = (y - self.mean_) / self.std_
        kwargs = {}
        if X_validation is not None:
            kwargs = dict(X_validation=X_validation,
                          y_validation=(y_validation - self.mean_) / self.std_)
        self.model.fit(X, y_s, **kwargs)
        return self

    def predict(self, X) -> np.ndarray:
        pred = np.asarray(self.model.predict(X), dtype=float) * self.std_ + self.mean_
        return np.clip(pred, 0.0, None) if self.clip_at_zero else pred


def paper_mlp(seed: int) -> MLP:
    """7-5-1 style network of De Vito et al. (2008): 5 tanh units, RPROP."""
    trainer = TorchTrainer(
        optimizer="rprop", learning_rate=0.01, epochs=1000, batch_size=None,
        seed=seed, patience=50, min_delta=0.0,
    )
    return MLP(trainer, hidden_layers=(5,), activation="tanh")


def _summarize(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    metrics = ["mae", "rmse", "r2", "bias", "spearman", "mre", "mape",
               "negative_prediction_share", "training_time"]
    grouped = frame.groupby(keys, sort=False)[metrics].agg(["mean", "std"])
    grouped.columns = [f"{m}_{s}" for m, s in grouped.columns]
    grouped["n_runs"] = frame.groupby(keys, sort=False).size()
    return grouped.reset_index()


# --------------------------------------------------------------------------- #
# E1 — target scaling + clipping on the canonical D2 split
# --------------------------------------------------------------------------- #
def run_e1(seeds: tuple[int, ...], pipeline: PipelineResult | None = None) -> pd.DataFrame:
    p = pipeline or run_d2_pipeline()
    y_test = p.y_test.to_numpy(dtype=float)
    rows: list[dict[str, object]] = []

    def record(name: str, variant: str, seed: int | None, model, validation: bool):
        started = perf_counter()
        if validation:
            model.fit(p.X_train, p.y_train, X_validation=p.X_validation,
                      y_validation=p.y_validation)
        else:
            model.fit(p.X_train, p.y_train)
        elapsed = perf_counter() - started
        rows.append({"model": name, "variant": variant, "seed": seed,
                     **score(y_test, model.predict(p.X_test)),
                     "training_time": elapsed})

    record("LinearRegression", "D2 (ham)", None, LinearRegression(), False)
    record("LinearRegression", "sıfırda kırpma", None,
           TargetScaled(LinearRegression(), scale_target=False), False)
    for seed in seeds:
        record("MLP", "D2 (ham)", seed, MLP(_trainer(seed)), True)
        record("MLP", "hedef ölçekleme + kırpma", seed,
               TargetScaled(MLP(_trainer(seed))), True)
        record("RBFRegressor", "D2 (ham)", seed, RBFRegressor(seed=seed), True)
        record("RBFRegressor", "hedef ölçekleme + kırpma", seed,
               TargetScaled(RBFRegressor(seed=seed)), True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# D1 — paper-protocol control (2 × 2 design)
# --------------------------------------------------------------------------- #
def _chronological(features: tuple[str, ...]) -> PipelineResult:
    return run_pipeline(
        target_column=D2_TARGET, train_end=D2_TRAIN_END,
        validation_end=D2_VALIDATION_END, imputation_strategy="mean",
        feature_columns=list(features),
        allow_c6h6_s2_sensitivity="PT08.S2(NMHC)" in features,
        embargo_hours=D2_EMBARGO_HOURS, scaling="standard",
        start_timestamp=D2_TRAIN_START, end_timestamp_exclusive=D2_TEST_END,
    )


def run_d1(seeds: tuple[int, ...]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for input_label, features in (("S2 dahil (7 girdi)", S2_FEATURES),
                                  ("S2 hariç (6 girdi)", D2_FEATURE_COLUMNS)):
        p = _chronological(features)

        # (a) chronological D2 test period — preprocessing already train-fit.
        y_test = p.y_test.to_numpy(dtype=float)
        lr = LinearRegression().fit(p.X_train, p.y_train)
        rows.append({"inputs": input_label, "evaluation": "kronolojik test",
                     "model": "LinearRegression", "seed": None, "fold": None,
                     **score(y_test, lr.predict(p.X_test)), "training_time": np.nan})
        for seed in seeds:
            model = paper_mlp(seed)
            started = perf_counter()
            model.fit(p.X_train, p.y_train, X_validation=p.X_validation,
                      y_validation=p.y_validation)
            rows.append({"inputs": input_label, "evaluation": "kronolojik test",
                         "model": "MLP 5-tanh RPROP", "seed": seed, "fold": None,
                         **score(y_test, model.predict(p.X_test)),
                         "training_time": perf_counter() - started})

        # (b) random 3-fold CV inside the training period (paper-like).
        X_raw = p.prepared_dataset.X.loc[p.X_train.index, list(features)]
        y_raw = p.prepared_dataset.y.loc[p.X_train.index].to_numpy(dtype=float)
        for seed in seeds:
            folds = KFold(n_splits=3, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(folds.split(X_raw)):
                imputer = SimpleImputer(strategy="mean").fit(X_raw.iloc[tr])
                scaler = StandardScaler().fit(imputer.transform(X_raw.iloc[tr]))

                # Imputer and scaler are fitted on the fold's training rows only.
                X_tr, X_te = (
                    pd.DataFrame(scaler.transform(imputer.transform(part)),
                                 index=part.index, columns=X_raw.columns)
                    for part in (X_raw.iloc[tr], X_raw.iloc[te])
                )
                y_tr, y_te = pd.Series(y_raw[tr], index=X_tr.index), y_raw[te]
                if seed == seeds[0]:
                    lr = LinearRegression().fit(X_tr, y_tr)
                    rows.append({"inputs": input_label, "evaluation": "rastgele 3-katlı CV",
                                 "model": "LinearRegression", "seed": None, "fold": fold,
                                 **score(y_te, lr.predict(X_te)), "training_time": np.nan})
                X_fit, X_val, y_fit, y_val = train_test_split(
                    X_tr, y_tr, test_size=0.2, random_state=seed)
                model = paper_mlp(seed)
                started = perf_counter()
                model.fit(X_fit, y_fit, X_validation=X_val, y_validation=y_val)
                rows.append({"inputs": input_label, "evaluation": "rastgele 3-katlı CV",
                             "model": "MLP 5-tanh RPROP", "seed": seed, "fold": fold,
                             **score(y_te, model.predict(X_te)),
                             "training_time": perf_counter() - started})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Command-line entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E1 ve D1 ek deneyleri")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--only", choices=["e1", "d1"], default=None)
    args = parser.parse_args(argv)
    seeds = tuple(args.seeds)
    output = RESULTS_ROOT / args.run_id
    output.mkdir(parents=True, exist_ok=False)  # never overwrite earlier runs

    config = {"run_id": args.run_id, "seeds": list(seeds),
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "target": D2_TARGET, "unit": "µg/m³",
              "d2_features": list(D2_FEATURE_COLUMNS), "s2_features": list(S2_FEATURES),
              "paper_mlp": {"hidden_layers": [5], "activation": "tanh",
                            "optimizer": "rprop", "learning_rate": 0.01,
                            "epochs": 1000, "batch": "full", "patience": 50}}
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    if args.only in (None, "e1"):
        e1 = run_e1(seeds)
        e1.to_csv(output / "e1_runs.csv", index=False)
        _summarize(e1, ["model", "variant"]).to_csv(output / "e1_summary.csv", index=False)
        print(_summarize(e1, ["model", "variant"]).round(3).to_string(index=False))
    if args.only in (None, "d1"):
        d1 = run_d1(seeds)
        d1.to_csv(output / "d1_runs.csv", index=False)
        summary = _summarize(d1, ["inputs", "evaluation", "model"])
        summary.to_csv(output / "d1_summary.csv", index=False)
        print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
