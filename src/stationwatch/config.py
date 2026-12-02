"""Settings for stationwatch, kept out of the code.

Settings are read in layers, weakest first: defaults in the code, a YAML
file, STATIONWATCH_* environment variables, then values passed directly
(for example from the command line). The last layer wins. A misspelled
or invalid setting stops the run with a clear message.
"""

import os
from dataclasses import asdict, dataclass, fields

import yaml

MODELS = ("logreg", "forest")
ENV_PREFIX = "STATIONWATCH_"


@dataclass(frozen=True)
class Config:
    """All the settings one run needs, checked when the object is built."""

    seed: int = 7
    model: str = "logreg"
    C: float = 1.0
    n_estimators: int = 100
    max_depth: int = 0
    threshold: float = 0.5
    registry_dir: str = "registry"
    tracking_dir: str = "runs"
    reports_dir: str = "reports"

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Raise ValueError with a clear message if a setting is wrong."""
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if self.seed < 0:
            raise ValueError(f"seed must be 0 or more, got {self.seed}")
        if self.C <= 0:
            raise ValueError(f"C must be positive, got {self.C}")
        if self.n_estimators < 1:
            raise ValueError(
                f"n_estimators must be at least 1, got {self.n_estimators}"
            )
        if self.max_depth < 0:
            raise ValueError(
                f"max_depth must be 0 (no limit) or more, got {self.max_depth}"
            )
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold must be between 0 and 1, got {self.threshold}")
        return self

    def as_dict(self):
        """Return the settings as a plain dict, for logging and metadata."""
        return asdict(self)


def _field_types():
    return {f.name: f.type for f in fields(Config)}


def _coerce(name, value):
    """Turn an environment string into the type the field expects."""
    kind = _field_types()[name]
    try:
        if kind is int:
            return int(value)
        if kind is float:
            return float(value)
    except ValueError:
        raise ValueError(f"setting {name} has a bad value: {value!r}") from None
    return value


def _check_names(values, where):
    unknown = sorted(set(values) - set(_field_types()))
    if unknown:
        raise ValueError(f"unknown setting(s) in {where}: {unknown}")


def load_config(path=None, overrides=None, environ=None):
    """Build a Config from defaults, a YAML file, the environment, overrides.

    Later layers win. ``environ`` defaults to the real environment and is
    passed in by tests so they do not depend on the machine they run on.
    """
    values = Config().as_dict()

    if path is not None:
        with open(path, encoding="utf-8") as f:
            from_file = yaml.safe_load(f) or {}
        _check_names(from_file, f"file {path}")
        values.update(from_file)

    if environ is None:
        environ = os.environ
    from_env = {}
    for key, value in environ.items():
        if key.startswith(ENV_PREFIX):
            name = key[len(ENV_PREFIX) :].lower()
            from_env[name] = value
    _check_names(from_env, "environment")
    for name, value in from_env.items():
        values[name] = _coerce(name, value)

    if overrides:
        _check_names(overrides, "overrides")
        values.update(overrides)

    return Config(**values)
