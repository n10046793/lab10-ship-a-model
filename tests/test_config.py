"""Config: layered precedence, and bad settings stop with a clear message."""

import pytest

from stationwatch.config import Config, load_config


@pytest.mark.parametrize(
    "environ, overrides, expected_seed",
    [
        ({}, None, 7),  # file value
        ({"STATIONWATCH_SEED": "99"}, None, 99),  # environment beats file
        ({"STATIONWATCH_SEED": "99"}, {"seed": 5}, 5),  # override beats all
    ],
)
def test_precedence_file_env_override(environ, overrides, expected_seed):
    cfg = load_config("configs/forest.yaml", overrides=overrides, environ=environ)
    assert cfg.model == "forest"
    assert cfg.n_estimators == 200
    assert cfg.seed == expected_seed


def test_defaults_when_no_file():
    cfg = load_config(environ={})
    assert cfg.seed == 7
    assert cfg.model == "logreg"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "svm"},
        {"C": -1},
        {"n_estimators": 0},
        {"threshold": 1.5},
        {"seed": -3},
    ],
)
def test_invalid_settings_stop(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_misspelled_setting_stops(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("sead: 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown setting"):
        load_config(str(bad), environ={})


def test_misspelled_env_setting_stops():
    with pytest.raises(ValueError, match="unknown setting"):
        load_config(environ={"STATIONWATCH_SEAD": "3"})
