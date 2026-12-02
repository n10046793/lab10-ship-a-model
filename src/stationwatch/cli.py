"""Command line entry points: train one run, run the sweep, check the app.

python -m stationwatch.cli train --config configs/base.yaml --save
python -m stationwatch.cli sweep
python -m stationwatch.cli app-check
"""

import argparse
import csv
import json
import os
from pathlib import Path

from stationwatch.card import write_card
from stationwatch.config import Config, load_config
from stationwatch.data import load_data, split_data, train_fingerprint
from stationwatch.registry import load_version, save_version
from stationwatch.serve import check_inputs, load_serving_model, predict_one
from stationwatch.tracking import RunLog
from stationwatch.train import baseline_run, confusion_counts, evaluate, train_run


def add_override_args(parser):
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model", choices=["logreg", "forest"])
    parser.add_argument("--C", type=float)
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--threshold", type=float)


def overrides_from(args):
    overrides = {}
    for name in ("seed", "model", "C", "n_estimators", "max_depth", "threshold"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    return overrides


def cmd_train(args):
    cfg = load_config(args.config, overrides=overrides_from(args))
    df = load_data()
    train, valid, _test = split_data(df, cfg.seed)
    data_id = train_fingerprint(train)
    model, metrics = train_run(cfg, train, valid)
    log = RunLog(cfg.tracking_dir)
    run_id = log.record(cfg.as_dict(), metrics, data_id)
    print(f"run {run_id}: {cfg.model} validation {metrics}")
    if args.save:
        folder = save_version(model, cfg, metrics, data_id, cfg.registry_dir)
        write_card(folder)
        print(f"saved {folder}")


def sweep_grid(base):
    """The candidates: three logistic regressions and three forests."""
    grid = []
    for c in (0.1, 1.0, 10.0):
        grid.append(Config(**{**base.as_dict(), "model": "logreg", "C": c}))
    for trees, depth in ((50, 0), (200, 0), (200, 8)):
        grid.append(
            Config(
                **{
                    **base.as_dict(),
                    "model": "forest",
                    "n_estimators": trees,
                    "max_depth": depth,
                }
            )
        )
    return grid


def choose(candidates):
    """Pick the winner on validation F1, with a tie rule stated up front.

    Candidates within 0.01 F1 of the best are effectively tied. Among
    tied candidates, prefer logistic regression (simpler), then the
    smaller setting (smaller C, or fewer trees).
    """
    best_f1 = max(m["val_f1"] for _cfg, m in candidates)
    tied = [(cfg, m) for cfg, m in candidates if m["val_f1"] >= best_f1 - 0.01]

    def simplicity(item):
        cfg, _m = item
        if cfg.model == "logreg":
            return (0, cfg.C)
        return (1, cfg.n_estimators)

    tied.sort(key=simplicity)
    return tied[0], tied


def cmd_sweep(args):
    base = load_config(args.config, overrides=overrides_from(args))
    df = load_data()
    train, valid, test = split_data(df, base.seed)
    data_id = train_fingerprint(train)
    log = RunLog(base.tracking_dir)
    reports = Path(base.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    rows = []
    _model, baseline_metrics = baseline_run(train, valid, base.threshold)
    log.record({"model": "baseline"}, baseline_metrics, data_id, note="baseline")
    rows.append(
        {
            "model": "baseline",
            "C": "",
            "n_estimators": "",
            "max_depth": "",
            "seed": base.seed,
            **baseline_metrics,
            "data_id": data_id,
        }
    )

    candidates = []
    for cfg in sweep_grid(base):
        _model, metrics = train_run(cfg, train, valid)
        log.record(cfg.as_dict(), metrics, data_id)
        candidates.append((cfg, metrics))
        rows.append(
            {
                "model": cfg.model,
                "C": cfg.C,
                "n_estimators": cfg.n_estimators,
                "max_depth": cfg.max_depth,
                "seed": cfg.seed,
                **metrics,
                "data_id": data_id,
            }
        )
        print(
            f"{cfg.model} C={cfg.C} trees={cfg.n_estimators} "
            f"depth={cfg.max_depth}: val_f1={metrics['val_f1']}"
        )

    with (reports / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (chosen_cfg, chosen_metrics), tied = choose(candidates)
    print(f"chosen: {chosen_cfg.model} (tied candidates: {len(tied)})")

    seed_scores = []
    for seed in (base.seed, base.seed + 1, base.seed + 2):
        cfg = Config(**{**chosen_cfg.as_dict(), "seed": seed})
        s_train, s_valid, _s_test = split_data(df, seed)
        _m, metrics = train_run(cfg, s_train, s_valid)
        seed_scores.append(metrics["val_f1"])
    val_mean = round(sum(seed_scores) / len(seed_scores), 4)
    print(
        f"chosen over seeds: mean val_f1={val_mean}, "
        f"range {min(seed_scores)} to {max(seed_scores)}"
    )

    final_model, _m = train_run(chosen_cfg, train, valid)
    test_metrics = {
        f"test_{k}": v
        for k, v in evaluate(final_model, test, chosen_cfg.threshold).items()
    }
    test_counts = confusion_counts(final_model, test, chosen_cfg.threshold)
    print(f"test (scored once): {test_metrics} counts={test_counts}")

    shipped_version = None
    for kind in ("logreg", "forest"):
        kind_candidates = [(c, m) for c, m in candidates if c.model == kind]
        kind_cfg, kind_metrics = max(kind_candidates, key=lambda cm: cm[1]["val_f1"])
        kind_model, _m = train_run(kind_cfg, train, valid)
        extra = {"baseline_metrics": baseline_metrics}
        if kind == chosen_cfg.model:
            # Save the chosen settings, not the kind's best, so the
            # metadata describes the model that is actually in the file.
            kind_cfg, kind_metrics = chosen_cfg, chosen_metrics
            kind_model = final_model
            extra["test_metrics"] = test_metrics
            extra["test_counts"] = test_counts
        folder = save_version(
            kind_model, kind_cfg, kind_metrics, data_id, base.registry_dir, extra=extra
        )
        write_card(folder)
        print(f"saved {folder}")
        if kind == chosen_cfg.model:
            shipped_version = folder.name

    final = {
        "chosen_config": chosen_cfg.as_dict(),
        "shipped_version": shipped_version,
        "validation_seeds": [base.seed, base.seed + 1, base.seed + 2],
        "validation_f1_mean": val_mean,
        "validation_f1_min": min(seed_scores),
        "validation_f1_max": max(seed_scores),
        "baseline_validation": baseline_metrics,
        "test_metrics": test_metrics,
        "test_counts": test_counts,
        "data_fingerprint": data_id,
    }
    with (reports / "final.json").open("w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    print(f"wrote {reports / 'results.csv'} and {reports / 'final.json'}")


def cmd_app_check(args):
    root = os.environ.get("MODEL_ROOT", "registry")
    model, metadata = load_serving_model()
    threshold = metadata["config"]["threshold"]
    lines = [f"stationwatch serving {metadata['version']} from {root} on port 7860"]

    good = {
        "hour": 8,
        "weekday": 1,
        "temp_c": 22,
        "rain_mm": 0,
        "capacity": 19,
        "bikes_now": 2,
        "event_nearby": 1,
        "minutes_since_restock": 500,
    }
    chance = predict_one(model, good)
    lines.append(f"Prediction for inputs {good}:")
    lines.append(
        f"Chance of running empty in the next hour: {chance:.1%} "
        f"(warning threshold {threshold})."
    )

    bad = {**good, "hour": 99}
    lines.append(f"Out-of-range input {bad}:")
    lines.append(check_inputs(bad))

    try:
        load_version(root, "v9999")
        lines.append("v9999 loaded, which should not happen.")
    except FileNotFoundError as e:
        lines.append("Starting with MODEL_VERSION=v9999:")
        lines.append(str(e))

    reports = Path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (reports / "app_check.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(prog="stationwatch")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train one run from a config file")
    add_override_args(p_train)
    p_train.add_argument(
        "--save", action="store_true", help="save the model as a new registry version"
    )
    p_train.set_defaults(func=cmd_train)

    p_sweep = sub.add_parser("sweep", help="baseline, sweep, choose, test, save")
    add_override_args(p_sweep)
    p_sweep.set_defaults(func=cmd_sweep)

    p_check = sub.add_parser("app-check", help="write reports/app_check.txt")
    p_check.set_defaults(func=cmd_app_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
