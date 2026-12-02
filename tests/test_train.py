"""Training: same settings give identical metrics; models beat baseline."""

from bike_data import make_station_hours
from stationwatch.config import Config
from stationwatch.data import split_data
from stationwatch.train import baseline_run, train_run


def small_split():
    df = make_station_hours(n=1500, seed=0)
    return split_data(df, seed=7)


def test_same_config_identical_metrics():
    train, valid, _test = small_split()
    cfg = Config(model="forest", n_estimators=20, seed=7)
    _m1, metrics1 = train_run(cfg, train, valid)
    _m2, metrics2 = train_run(cfg, train, valid)
    assert metrics1 == metrics2


def test_chosen_model_kind_beats_baseline_on_f1():
    train, valid, _test = small_split()
    _base, baseline_metrics = baseline_run(train, valid, threshold=0.5)
    cfg = Config(model="forest", n_estimators=50, seed=7)
    _model, metrics = train_run(cfg, train, valid)
    assert metrics["val_f1"] > baseline_metrics["val_f1"]
    # The baseline finds no empty stations, so its F1 is zero.
    assert baseline_metrics["val_f1"] == 0.0
