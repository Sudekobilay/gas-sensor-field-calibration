from Kaynak_Kodlar import results_api


def test_experiments_lists_existing_groups():
    listed = results_api.list_experiments()
    assert "d2_uci_seed42_20261211" in listed["D2"]
    assert "d3_uci_seed42_20261211" in listed["D3"]
    assert "d4_uci_seed42_20261211" in listed["D4"]


def test_d2_and_d3_return_metrics_and_duration():
    d2 = results_api.experiment_summary("D2", "d2_uci_seed42_20261211")
    d3 = results_api.experiment_summary("D3", "d3_uci_seed42_20261211")
    assert len(d2["metrics"]) == 6
    assert {row["model"] for row in d2["metrics"]} == {
        "LinearRegression", "MLP", "MLP-LM", "RBFRegressor", "LSTM", "GRU"
    }
    assert len(d3["metrics"]) == 24
    assert {row["calendar_weeks"] for row in d3["metrics"]} == {1, 2, 4, 8}
    durations = results_api.training_duration("D2", d2["run_id"])
    assert len(durations) == 6
    assert all(row["training_time_mean"] > 0 for row in durations)


def test_d4_exposes_monthly_metrics():
    d4 = results_api.experiment_summary("D4", "d4_uci_seed42_20261211")
    assert len(d4["monthly_performance"]) == 24
    assert {row["month"] for row in d4["monthly_performance"]} == {
        "2005-01", "2005-02", "2005-03", "2005-04"
    }
    assert len(d4["monthly_json"]["metrics"]) == 24


def test_frappe_decision_and_report_are_exposed():
    audit = results_api.frappe_audit()
    assert "not suitable" in audit["decision"]["decision"]
    assert audit["compatibility"]
    assert "QA/QC" in audit["report"]


def test_each_read_route_has_complete_real_payload():
    payloads = results_api.endpoint_payloads()
    assert len(payloads["GET /api/experiments"]["D2"]) >= 1
    assert len(payloads["GET /api/experiments/D2"]["metrics"]) == 6
    assert len(payloads["GET /api/experiments/D3"]["metrics"]) == 24
    assert len(payloads["GET /api/experiments/D4"]["monthly_performance"]) == 24
    assert len(payloads["GET /api/experiments/D2/training-time"]) == 6
    assert payloads["GET /api/frappe"]["compatibility"]


def test_invalid_experiment_group_is_rejected():
    try:
        results_api.experiment_summary("unknown")
    except ValueError as exc:
        assert "Unknown" in str(exc)
    else:
        raise AssertionError("Unknown group should be rejected")


def test_latest_run_uses_name_date_stamp_not_file_times():
    listed = results_api.list_experiments()["D2"]
    assert listed[-1] == "d2_uci_5seed_20261215"
    assert results_api.experiment_summary("D2")["run_id"] == "d2_uci_5seed_20261215"


def test_legacy_two_row_header_comparison_is_flattened():
    legacy = results_api.experiment_summary("D2", "d2_uci_seed42_20261210_v2")
    assert len(legacy["metrics"]) == 5
    assert {"model", "mae_mean", "r2_mean"} <= set(legacy["metrics"][0])


def test_d2_predictions_are_aligned_for_all_models():
    payload = results_api.d2_predictions("d2_uci_seed42_20261211", seed=42)
    assert set(payload["models"]) == {
        "LinearRegression", "MLP", "MLP-LM", "RBFRegressor", "LSTM", "GRU"
    }
    assert len(payload["rows"]) == 2064
    assert {"timestamp", "actual", "GRU"} <= set(payload["rows"][0])


def test_unknown_seed_predictions_raise_not_found():
    try:
        results_api.d2_predictions("d2_uci_seed42_20261211", seed=999)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing seed should raise FileNotFoundError")


def test_supplementary_results_expose_e1_d1_and_paper_reference():
    payload = results_api.supplementary_results()
    assert payload["paper_reference"]["mae"] == 0.0337
    assert len(payload["d1"]) == 8
    assert {row["variant"] for row in payload["e1"]} >= {"D2 (ham)"}
