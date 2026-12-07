"""Dry run: a fake BEAR that follows the same file protocol, plus a synthetic score.

FakeBear watches schedule/P<n>/ in a temporary data_path, "prints" each request
(delete request file, append to LogP<n>.csv, write a Post photo and metadata),
so the runner's real file handling is exercised without hardware or TensorFlow.
"""

from __future__ import annotations

import csv
import threading
import time

import numpy as np

from .bear import BearInterface
from .params import ParameterSpace


class FakeBear(threading.Thread):
    def __init__(self, bear: BearInterface, print_seconds: float = 0.2, fail_every: int = 0):
        super().__init__(daemon=True)
        self.bear = bear
        self.print_seconds = print_seconds
        self.fail_every = fail_every
        self.next_bear_id = 90000
        self._halt = threading.Event()  # not "_stop": that name is used by threading.Thread

    def stop(self):
        self._halt.set()

    def run(self):
        sched = self.bear.schedule_dir
        sched.mkdir(parents=True, exist_ok=True)
        (self.bear.data_path / "pictures").mkdir(parents=True, exist_ok=True)
        (self.bear.data_path / "MetaData").mkdir(parents=True, exist_ok=True)
        while not self._halt.is_set():
            requests = sorted(p for p in sched.iterdir() if "request" in p.name)
            if not requests:
                time.sleep(0.05)
                continue
            req = requests[0]
            with open(req, newline="") as fh:
                row = next(csv.DictReader(fh))
            req.unlink()
            bear_id = self.next_bear_id
            self.next_bear_id += 1
            new_log = not self.bear.log_path.exists()
            with open(self.bear.log_path, "a", newline="") as fh:
                if new_log:
                    fh.write("RequestID,BearID\n")
                fh.write(f"{row['RequestID']},{bear_id}\n")
            time.sleep(self.print_seconds)
            failed = int(self.fail_every > 0 and (bear_id - 89999) % self.fail_every == 0)
            with open(self.bear.metadata_path(bear_id), "w", newline="") as fh:
                fh.write(f"BearID,RequestID,Failed\n{bear_id},{row['RequestID']},{failed}\n")
            self.bear.photo_path(bear_id).write_bytes(b"fake png")


class SyntheticScorer:
    """Smooth peak in the unit cube plus noise, standing in for the image score."""

    uses_parameters = True

    def __init__(self, space: ParameterSpace, optimum_unit=None, width: float = 0.3,
                 noise: float = 0.01, seed: int = 0):
        self.space = space
        self.opt = np.asarray(optimum_unit if optimum_unit is not None
                              else [0.2, 0.75, 0.3, 0.5, 0.5][: space.dim], dtype=float)
        self.width = width
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def score(self, photo_path, values: dict) -> float:
        u = self.space.to_unit(values)
        base = 0.3 + 0.65 * np.exp(-np.sum(((u - self.opt) / self.width) ** 2))
        return float(np.clip(base + self.rng.normal(0, self.noise), 0, 0.999))
