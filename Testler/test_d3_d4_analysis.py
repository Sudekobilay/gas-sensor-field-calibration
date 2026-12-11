import json

import pandas as pd
import pytest

from Kaynak_Kodlar.d3_d4_analysis import (
    analyze_d4_monthly,
    calculate_monthly_metrics,
    training_window_start,
)
from Kaynak_Kodlar.data.d2_protocol import D2_FEATURE_COLUMNS


@pytest.mark.parametrize(
    ("weeks", "expected"),
    [
        (1, "2004-10-23 00:00:00"),
        (2, "2004-10-16 00:00:00"),
        (4, "2004-10-02 00:00:00"),
        (8, "2004-09-04 00:00:00"),
    ],
)
def test_d3_training_window_starts_are_calendar_weeks(weeks, expected):
    assert str(training_window_start(weeks)) == expected


def test_d4_monthly_metrics_compute_count_errors_bias_and_r2():
    rows = pd.DataFrame(
        {
            "timestamp": ["2005-01-01", "2005-01-02", "2005-02-01"],
            "actual": [1.0, 3.0, 2.0],
            "predicted": [2.0, 2.0, 4.0],
        }
    )
    result = calculate_monthly_metrics(rows)
    assert result["month"].tolist() == ["2005-01", "2005-02"]
    assert result["sample_count"].tolist() == [2, 1]
    assert result.loc[0, "mae"] == 1.0
    assert result.loc[0, "rmse"] == 1.0
    assert result.loc[0, "bias"] == 0.0
    assert result.loc[0, "r2"] == 0.0
    assert pd.isna(result.loc[1, "r2"])


def test_d4_reads_existing_records_and_writes_graph_ready_outputs(tmp_path):
    metrics_dir = tmp_path / "d2" / "artifacts" / "metrics"
    metrics_dir.mkdir(parents=True)
    source = {"repository_relative_path": "Veri_Seti/raw/AirQualityUCI.xlsx", "sha256": "a" * 64}
    model_stems = {
        "linearregression_seed42_C6H6-GT_LinearRegression": "LinearRegression",
        "mlp_seed42_C6H6-GT_MLP": "MLP",
        "mlplm_seed42_C6H6-GT_MLP": "MLP-LM",
        "rbf_seed42_C6H6-GT_RBFRegressor": "RBF",
        "lstm_seed42_C6H6-GT_LSTM": "LSTM",
        "gru_seed42_C6H6-GT_GRU": "GRU",
    }
    predictions = pd.DataFrame(
        {
            "timestamp": ["2005-01-01 00:00:00", "2005-02-01 00:00:00"],
            "observation_id": ["id1", "id2"],
            "actual": [1.0, 3.0],
            "predicted": [1.5, 2.0],
        }
    )
    for stem, _model in model_stems.items():
        config = {
            "target": {"column": "C6H6(GT)", "unit": "µg/m³"},
            "features": list(D2_FEATURE_COLUMNS),
            "source_file": source,
        }
        text = json.dumps(config, ensure_ascii=False)
        if stem.startswith("mlplm_"):
            text += r"\n"
        (metrics_dir / f"d2_uci_seed42_{stem}_config.json").write_text(text, encoding="utf-8")
        predictions.to_csv(metrics_dir / f"d2_uci_seed42_{stem}_predictions.csv", index=False)

    output = tmp_path / "d4"
    monthly = analyze_d4_monthly(d2_run_directory=tmp_path / "d2", output_directory=output)
    assert len(monthly) == 12
    assert set(monthly["model"]) == set(model_stems.values())
    assert (output / "monthly_metrics.csv").is_file()
    payload = json.loads((output / "monthly_metrics.json").read_text(encoding="utf-8"))
    assert payload["source_file"] == source
    assert "sensör yaşlanmasının kanıtı değildir" in (output / "report.md").read_text(encoding="utf-8")


def test_d4_rejects_misaligned_existing_prediction_rows(tmp_path):
    metrics_dir = tmp_path / "d2" / "artifacts" / "metrics"
    metrics_dir.mkdir(parents=True)
    source = {"repository_relative_path": "source.xlsx", "sha256": "b" * 64}
    stem_to_model = [
        ("linearregression_seed42_C6H6-GT_LinearRegression", "LinearRegression"),
        ("mlp_seed42_C6H6-GT_MLP", "MLP"),
        ("mlplm_seed42_C6H6-GT_MLP", "MLP-LM"),
        ("rbf_seed42_C6H6-GT_RBFRegressor", "RBF"),
        ("lstm_seed42_C6H6-GT_LSTM", "LSTM"),
        ("gru_seed42_C6H6-GT_GRU", "GRU"),
    ]
    for position, (stem, _model) in enumerate(stem_to_model):
        config = {"target": {"column": "C6H6(GT)"}, "features": list(D2_FEATURE_COLUMNS), "source_file": source}
        (metrics_dir / f"d2_{stem}_config.json").write_text(json.dumps(config), encoding="utf-8")
        pd.DataFrame(
            {
                "timestamp": ["2005-01-01"],
                "observation_id": [f"id{position}"],
                "actual": [1.0],
                "predicted": [1.1],
            }
        ).to_csv(metrics_dir / f"d2_{stem}_predictions.csv", index=False)
    with pytest.raises(ValueError, match="prediction mismatch"):
        analyze_d4_monthly(d2_run_directory=tmp_path / "d2", output_directory=tmp_path / "d4")
