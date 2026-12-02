"""Registry: versions never overwrite, load by name and latest, hash check."""

import pytest

from bike_data import make_station_hours
from stationwatch.card import write_card
from stationwatch.config import Config
from stationwatch.data import split_data, train_fingerprint
from stationwatch.registry import (
    IntegrityError,
    list_versions,
    load_version,
    save_version,
)
from stationwatch.train import train_run


def trained(tmp_path):
    df = make_station_hours(n=1200, seed=0)
    train, valid, _test = split_data(df, seed=7)
    cfg = Config(model="logreg", seed=7)
    model, metrics = train_run(cfg, train, valid)
    return model, cfg, metrics, train_fingerprint(train)


def test_two_saves_two_versions_no_overwrite(tmp_path):
    model, cfg, metrics, data_id = trained(tmp_path)
    root = tmp_path / "registry"
    first = save_version(model, cfg, metrics, data_id, root)
    second = save_version(model, cfg, metrics, data_id, root)
    assert first.name == "v0001"
    assert second.name == "v0002"
    assert list_versions(root) == ["v0001", "v0002"]

    _m, meta_named = load_version(root, "v0001")
    _m, meta_latest = load_version(root, "latest")
    assert meta_named["version"] == "v0001"
    assert meta_latest["version"] == "v0002"


def test_damaged_model_file_is_refused(tmp_path):
    model, cfg, metrics, data_id = trained(tmp_path)
    root = tmp_path / "registry"
    folder = save_version(model, cfg, metrics, data_id, root)
    with (folder / "model.joblib").open("ab") as f:
        f.write(b"x")
    with pytest.raises(IntegrityError):
        load_version(root, "v0001")


def test_missing_version_names_what_exists(tmp_path):
    model, cfg, metrics, data_id = trained(tmp_path)
    root = tmp_path / "registry"
    save_version(model, cfg, metrics, data_id, root)
    with pytest.raises(FileNotFoundError, match="v9999"):
        load_version(root, "v9999")


def test_model_card_headings_and_baseline(tmp_path):
    model, cfg, metrics, data_id = trained(tmp_path)
    root = tmp_path / "registry"
    baseline = {
        "val_f1": 0.0,
        "val_precision": 0.0,
        "val_recall": 0.0,
        "val_accuracy": 0.75,
    }
    folder = save_version(
        model, cfg, metrics, data_id, root, extra={"baseline_metrics": baseline}
    )
    card_path = write_card(folder)
    text = card_path.read_text(encoding="utf-8")
    for heading in (
        "## Intended use",
        "## Model",
        "## Data",
        "## Results",
        "## Limits",
    ):
        assert heading in text
    assert "baseline" in text.lower()
    assert data_id in text
