"""Experiment tracking by hand: one JSON line per run in runs/runs.jsonl."""

import json
import subprocess
import time
import uuid
from pathlib import Path


def git_commit():
    """Return the short Git commit of the code, or 'unknown' outside a repo."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class RunLog:
    """Append one line per run, so every result can be traced later."""

    def __init__(self, folder="runs"):
        self.path = Path(folder) / "runs.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, params, metrics, data_id="", note=""):
        entry = {
            "run_id": uuid.uuid4().hex[:8],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_commit": git_commit(),
            "data_id": data_id,
            "params": params,
            "metrics": metrics,
            "note": note,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry["run_id"]

    def read_runs(self):
        """Return every recorded run as a list of dicts, oldest first."""
        if not self.path.exists():
            return []
        runs = []
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    runs.append(json.loads(line))
        return runs

    def best_run(self, metric="val_f1"):
        """Return the run with the highest value of one metric, or None."""
        runs = [r for r in self.read_runs() if metric in r["metrics"]]
        if not runs:
            return None
        return max(runs, key=lambda r: r["metrics"][metric])
