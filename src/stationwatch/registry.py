"""Versioned model storage: one folder per version, never overwritten.

Each version holds the model file, a metadata.json recording how it was
made, and a MODEL_CARD.md. The metadata stores the hash of the model
file from the moment of saving, and loading recomputes it first. A file
that does not match its recorded hash is refused.
"""

import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy
import pandas
import sklearn


class IntegrityError(Exception):
    """Raised when a model file does not match its recorded hash."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions():
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "joblib": joblib.__version__,
    }


def list_versions(root):
    """Return the saved version names in order, for example ['v0001']."""
    root = Path(root)
    if not root.exists():
        return []
    names = [p.name for p in root.iterdir() if p.is_dir()]
    return sorted(n for n in names if n.startswith("v") and n[1:].isdigit())


def next_version(root):
    versions = list_versions(root)
    if not versions:
        return "v0001"
    return f"v{int(versions[-1][1:]) + 1:04d}"


def save_version(model, cfg, metrics, data_id, root, extra=None):
    """Save a model as the next version. Never overwrites an old version."""
    root = Path(root)
    version = next_version(root)
    folder = root / version
    if folder.exists():
        raise FileExistsError(f"version folder already exists: {folder}")
    folder.mkdir(parents=True)

    model_path = folder / "model.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "version": version,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": cfg.as_dict(),
        "metrics": metrics,
        "data_id": data_id,
        "model_sha256": file_sha256(model_path),
        "libraries": library_versions(),
    }
    if extra:
        metadata.update(extra)
    with (folder / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return folder


def read_metadata(root, version="latest"):
    """Return the metadata dict for one version, without loading the model."""
    root = Path(root)
    if version == "latest":
        versions = list_versions(root)
        if not versions:
            raise FileNotFoundError(f"no model versions in {root}")
        version = versions[-1]
    folder = root / version
    if not folder.exists():
        have = list_versions(root)
        raise FileNotFoundError(f"{version} not found in {root}; have {have}")
    with (folder / "metadata.json").open(encoding="utf-8") as f:
        return json.load(f)


def load_version(root, version="latest"):
    """Load a saved model by name, or the latest. Refuses a damaged file."""
    root = Path(root)
    metadata = read_metadata(root, version)
    version = metadata["version"]
    model_path = root / version / "model.joblib"
    if file_sha256(model_path) != metadata["model_sha256"]:
        raise IntegrityError(
            f"{model_path} does not match its recorded hash; refusing to load"
        )
    saved_sklearn = metadata["libraries"].get("scikit-learn")
    if saved_sklearn != sklearn.__version__:
        print(
            f"Warning: model was saved with scikit-learn {saved_sklearn}, "
            f"this environment has {sklearn.__version__}"
        )
    return joblib.load(model_path), metadata
