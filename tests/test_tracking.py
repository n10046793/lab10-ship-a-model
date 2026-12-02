"""Tracking: runs are recorded and the best one can be found."""

from stationwatch.tracking import RunLog


def test_run_log_records_and_finds_best(tmp_path):
    log = RunLog(tmp_path / "runs")
    log.record({"model": "logreg"}, {"val_f1": 0.40}, data_id="abc")
    best_id = log.record({"model": "forest"}, {"val_f1": 0.55}, data_id="abc")
    log.record({"model": "logreg"}, {"val_f1": 0.45}, data_id="abc")

    runs = log.read_runs()
    assert len(runs) == 3
    assert runs[0]["data_id"] == "abc"
    assert "git_commit" in runs[0]

    best = log.best_run("val_f1")
    assert best["run_id"] == best_id
    assert best["metrics"]["val_f1"] == 0.55
