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
