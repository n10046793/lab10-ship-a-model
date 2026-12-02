"""The model card, generated from the saved metadata.

The numbers on the card come from metadata.json, so they cannot drift
away from the numbers on the model. The intended use and the limits are
written by a person, because only a person knows where the model will
be used and what it has not seen.
"""

import json
from pathlib import Path

INTENDED_USE = (
    "Warn the Lakeshore Bike Share operations team, one hour ahead, that "
    "a station is likely to run out of bikes, so a van can be sent early. "
    "It is a warning tool for staff, not a promise to riders, and it must "
    "not be used to judge individual staff or riders."
)

LIMITS = (
    "The model was trained on invented station-hour records, not on real "
    "Lakeshore Bike Share data, so it has not seen real rider behaviour, "
    "real weather, holidays, station closures, broken docks, or bikes "
    "taken out of service. It has not been tested on stations with "
    "capacities outside the training values, and it knows nothing about "
    "why a station emptied. Treat its output as a prompt to check, not "
    "as a fact."
)


def _fmt(metrics, prefix):
    return (
        f"F1 {metrics[prefix + 'f1']:.3f}, "
        f"precision {metrics[prefix + 'precision']:.3f}, "
        f"recall {metrics[prefix + 'recall']:.3f}, "
        f"accuracy {metrics[prefix + 'accuracy']:.3f}"
    )


def build_card_text(metadata):
    cfg = metadata["config"]
    metrics = metadata["metrics"]
    lines = [
        f"# Model card: stationwatch {metadata['version']}",
        "",
        "## Intended use",
        "",
        INTENDED_USE,
        "",
        "## Model",
        "",
        f"Model type: {cfg['model']} "
        f"(C={cfg['C']}, n_estimators={cfg['n_estimators']}, "
        f"max_depth={cfg['max_depth']}, threshold={cfg['threshold']}, "
        f"seed={cfg['seed']}). "
        f"Saved {metadata['created']} with scikit-learn "
        f"{metadata['libraries']['scikit-learn']}.",
        "",
        "## Data",
        "",
        "Invented station-hour records from bike_data.py "
        "(make_station_hours, default arguments), split once into "
        "training, validation and test rows (60/20/20, stratified). "
        f"Training data fingerprint: {metadata['data_id']}.",
        "",
        "## Results",
        "",
        f"Validation (chosen on F1): {_fmt(metrics, 'val_')}.",
    ]
    baseline = metadata.get("baseline_metrics")
    if baseline:
        lines.append(
            "Most-common-label baseline on the same validation rows: "
            f"{_fmt(baseline, 'val_')}. The baseline finds no empty "
            "stations at all, which is why accuracy alone is not used."
        )
    test = metadata.get("test_metrics")
    counts = metadata.get("test_counts")
    if test:
        lines.append(
            "The test rows were scored once, for this chosen model only: "
            f"{_fmt(test, 'test_')}."
        )
        if counts:
            lines.append(
                f"Where it does worst on the test rows: it missed "
                f"{counts['fn']} stations that ran empty and raised "
                f"{counts['fp']} false alarms."
            )
    else:
        lines.append(
            "The test rows were not scored for this version. They were "
            "scored once, for the shipped version only."
        )
    lines += ["", "## Limits", "", LIMITS, ""]
    return "\n".join(lines)


def write_card(version_dir):
    """Write MODEL_CARD.md into a version folder, from its metadata."""
    version_dir = Path(version_dir)
    with (version_dir / "metadata.json").open(encoding="utf-8") as f:
        metadata = json.load(f)
    card_path = version_dir / "MODEL_CARD.md"
    card_path.write_text(build_card_text(metadata), encoding="utf-8")
    return card_path
