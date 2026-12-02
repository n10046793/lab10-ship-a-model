"""App: a probability for good input, a clear message for bad input."""

import pytest

from bike_data import make_station_hours
from stationwatch.config import Config
from stationwatch.data import split_data
from stationwatch.serve import check_inputs, predict_one
from stationwatch.train import train_run

GOOD = {
    "hour": 8,
    "weekday": 1,
    "temp_c": 22,
    "rain_mm": 0,
    "capacity": 19,
    "bikes_now": 2,
    "event_nearby": 1,
    "minutes_since_restock": 500,
}


@pytest.fixture(scope="module")
def model():
    df = make_station_hours(n=1500, seed=0)
    train, valid, _test = split_data(df, seed=7)
    fitted, _metrics = train_run(Config(model="logreg"), train, valid)
    return fitted


def test_good_input_gives_probability(model):
    assert check_inputs(GOOD) is None
    chance = predict_one(model, GOOD)
    assert 0.0 <= chance <= 1.0


@pytest.mark.parametrize(
    "change",
    [
        {"hour": 99},
        {"weekday": 9},
        {"rain_mm": -1},
        {"bikes_now": 30},  # more bikes than the 19 docks
        {"temp_c": None},
    ],
)
def test_bad_input_gives_clear_message(change):
    values = {**GOOD, **change}
    message = check_inputs(values)
    assert message is not None
    assert len(message) > 10
