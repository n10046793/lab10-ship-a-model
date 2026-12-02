"""Data: the split has the right sizes and the parts do not overlap."""

from bike_data import make_station_hours
from stationwatch.data import split_data, train_fingerprint


def test_split_sizes_and_no_overlap():
    df = make_station_hours(n=1000, seed=0)
    train, valid, test = split_data(df, seed=7)
    assert len(train) == 600
    assert len(valid) == 200
    assert len(test) == 200
    train_idx = set(train.index)
    valid_idx = set(valid.index)
    test_idx = set(test.index)
    assert train_idx.isdisjoint(valid_idx)
    assert train_idx.isdisjoint(test_idx)
    assert valid_idx.isdisjoint(test_idx)


def test_same_seed_same_fingerprint_different_seed_different():
    df = make_station_hours(n=1000, seed=0)
    train_a, _v, _t = split_data(df, seed=7)
    train_b, _v, _t = split_data(df, seed=7)
    train_c, _v, _t = split_data(df, seed=8)
    assert train_fingerprint(train_a) == train_fingerprint(train_b)
    assert train_fingerprint(train_a) != train_fingerprint(train_c)
