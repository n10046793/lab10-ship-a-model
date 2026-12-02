"""Building models, fitting them, and scoring them the same way every time.

The measure we choose on is F1 on the validation rows. About one
station-hour in four runs empty, so a model that always says "no" is
right about three times in four and finds no empty stations at all.
Accuracy alone would flatter that useless model. F1 balances the two
mistakes the operations team cares about: missed empty stations (no van
sent) and false alarms (a van sent for nothing).
"""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bike_data import FEATURES, TARGET


def build_model(cfg):
    """Return an unfitted model for the settings in cfg."""
    if cfg.model == "logreg":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(C=cfg.C, max_iter=2000, random_state=cfg.seed),
                ),
            ]
        )
    if cfg.model == "forest":
        depth = None if cfg.max_depth == 0 else cfg.max_depth
        return RandomForestClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=depth,
            random_state=cfg.seed,
        )
    raise ValueError(f"unknown model {cfg.model!r}")


def evaluate(model, df, threshold):
    """Score a fitted model on one set of rows at the warning threshold."""
    y_true = df[TARGET]
    proba = model.predict_proba(df[FEATURES])[:, 1]
    y_pred = (proba >= threshold).astype(int)
    return {
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def confusion_counts(model, df, threshold):
    """Count the four outcomes, so misses and false alarms can be named."""
    y_true = df[TARGET].to_numpy()
    proba = model.predict_proba(df[FEATURES])[:, 1]
    y_pred = (proba >= threshold).astype(int)
    return {
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()),
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
    }


def train_run(cfg, train, valid):
    """Fit one model on the training rows and score it on validation rows."""
    model = build_model(cfg)
    model.fit(train[FEATURES], train[TARGET])
    metrics = evaluate(model, valid, cfg.threshold)
    return model, {f"val_{name}": value for name, value in metrics.items()}


def baseline_run(train, valid, threshold):
    """Score the most-common-label baseline on the same validation rows."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(train[FEATURES], train[TARGET])
    metrics = evaluate(model, valid, threshold)
    return model, {f"val_{name}": value for name, value in metrics.items()}
