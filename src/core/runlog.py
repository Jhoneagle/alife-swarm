"""Reproducibility harness: snapshot every run so a striking result is
reconstructable from an artifact, not from memory.

Writes a per-run directory holding the resolved config (plus seed and git
commit) and a CSV trace of whatever metrics the caller records.
"""
import csv
import dataclasses
import json
import subprocess
from datetime import datetime
from pathlib import Path


def git_commit():
    """Short commit hash of the working tree, or None if the repo has no commit."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


class RunLogger:
    def __init__(self, root="runs", stamp=None):
        stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self._rows = []

    def snapshot_config(self, config):
        if dataclasses.is_dataclass(config):
            data = dataclasses.asdict(config)
        else:
            data = dict(config)
        data["git_commit"] = git_commit()
        (self.dir / "config.json").write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
        return self

    def record(self, step, **metrics):
        self._rows.append({"step": step, **metrics})

    def write_metrics(self, name="metrics.csv"):
        if not self._rows:
            return None
        path = self.dir / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self._rows[0].keys()))
            writer.writeheader()
            writer.writerows(self._rows)
        return path
