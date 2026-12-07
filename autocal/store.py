"""Campaign state on disk: one row per trial in <campaign_dir>/trials.csv.

The file is rewritten atomically after every change, so the runner can be
stopped at any time and resumed from where it was.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path

PENDING = ("submitted", "printing")
SCORED = ("done", "failed")

BASE_COLUMNS = [
    "trial", "phase", "request_id", "status", "bear_id", "score",
    "pred_mean", "pred_std", "submitted_at", "picked_at", "finished_at",
    "ini_path", "gcode_path", "photo_path", "note",
]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class TrialStore:
    def __init__(self, path: str | Path, param_names: list[str]):
        self.path = Path(path)
        self.param_names = list(param_names)
        self.columns = BASE_COLUMNS[:3] + self.param_names + BASE_COLUMNS[3:]
        self.rows: list[dict] = []
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as fh:
                self.rows = [self._parse(r) for r in csv.DictReader(fh)]

    def _parse(self, row: dict) -> dict:
        out = dict(row)
        for key in ("trial", "request_id", "bear_id"):
            out[key] = int(float(row[key])) if row.get(key) not in (None, "") else None
        for key in ["score", "pred_mean", "pred_std"] + self.param_names:
            out[key] = float(row[key]) if row.get(key) not in (None, "") else None
        return out

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.columns, extrasaction="ignore")
            writer.writeheader()
            for r in self.rows:
                writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in self.columns})
        os.replace(tmp, self.path)

    def add(self, **fields) -> dict:
        row = {c: None for c in self.columns}
        row.update(fields)
        row["trial"] = len(self.rows) + 1
        if row.get("submitted_at") is None:
            row["submitted_at"] = now()
        self.rows.append(row)
        self.save()
        return row

    def update(self, row: dict, **fields) -> None:
        row.update(fields)
        self.save()

    # ----- queries -----------------------------------------------------------
    def pending(self) -> list[dict]:
        return [r for r in self.rows if r["status"] in PENDING]

    def scored(self) -> list[dict]:
        return [r for r in self.rows if r["status"] in SCORED and r["score"] is not None]

    def count(self, phase: str, statuses=None) -> int:
        return sum(1 for r in self.rows if r["phase"] == phase and (statuses is None or r["status"] in statuses))

    def request_ids(self) -> set[int]:
        return {r["request_id"] for r in self.rows if r["request_id"] is not None}

    def best(self) -> dict | None:
        rows = self.scored()
        return max(rows, key=lambda r: r["score"]) if rows else None
