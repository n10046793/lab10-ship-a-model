"""Loading the station-hour records, splitting them once, fingerprinting."""

import hashlib

import numpy as np
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


def load_data():
    """Return the 6,000 invented station-hour records, defaults as given."""
    return make_station_hours()


def split_data(df, seed):
    """Split once into training, validation and test rows, 60/20/20.

    The split is stratified, so each part keeps about the same share of
    empty stations, and it is made before anything is fitted.
    """
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return train, valid, test


def fingerprint(*arrays):
    """Hash the data itself, so different rows give a different fingerprint."""
    digest = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()[:16]


def train_fingerprint(train):
    """Fingerprint the exact training rows a run was fitted on."""
    return fingerprint(train[FEATURES].to_numpy(), train[TARGET].to_numpy())
