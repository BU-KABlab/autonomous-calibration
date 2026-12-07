"""Campaign runner: the closed loop.

  initial design (LHS, n_initial points, all queued at once)
  -> for each finished print: photo -> crop -> score
  -> once nothing is pending: fit GP on all scored trials, suggest 1 point, queue it
  -> repeat until converged: the best score has not improved in the last
     `patience` (default 5) scored BO trials; the best trial is the result.
     Also stops on max_iterations / target_score (optional) or when too many
     prints in a row time out.

State lives in <output_dir>/<name>/trials.csv; rerunning the same config resumes.
"""

from __future__ import annotations

import logging
import shutil
import time
from datetime import datetime, timedelta

import numpy as np

from . import optimizer, slicer
from .bear import BearInterface
from .config import campaign_dir
from .params import ParameterSpace
from .sampling import initial_design
from .store import TrialStore, now

log = logging.getLogger("autocal")


class CampaignRunner:
    def __init__(self, cfg: dict, bear: BearInterface | None = None, scorer=None):
        self.cfg = cfg
        self.camp = cfg["campaign"]
        self.dir = campaign_dir(cfg)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.space = ParameterSpace(cfg["parameters"])
        self.store = TrialStore(self.dir / "trials.csv", self.space.names)
        b = cfg["bear"]
        self.bear = bear or BearInterface(b["data_path"], b["printer"], b["request"],
                                          b["photo_position"], b["poll_seconds"])
        self._scorer = scorer
        self.timeout = timedelta(hours=float(b["timeout_hours"]))

    # ----- setup -------------------------------------------------------------
    def _snapshot_config(self) -> None:
        src = self.cfg.get("_config_path")
        if src:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(src, self.dir / f"config_{stamp}.yaml")

    @property
    def scorer(self):
        if self._scorer is None:
            from .scoring import ImageScorer
            sc = self.cfg["scoring"]
            log.info("Loading scorer (%s, %s); reference %s", sc["backend"], sc["method"], sc["reference_image"])
            self._scorer = ImageScorer(sc["reference_image"], sc["crop"], sc["backend"], sc["method"],
                                       sc["patch_size"], sc["patch_stride"], sc["enhance"])
        return self._scorer

    # ----- main loop ---------------------------------------------------------
    def run(self) -> dict | None:
        log.info("Campaign %s -> %s", self.camp["name"], self.dir)
        self._snapshot_config()
        while True:
            self.poll_pending()
            reason = self.stop_reason()
            if reason:
                log.info("Stopping: %s", reason)
                break
            if not self.store.pending():
                self.queue_next()
                continue
            time.sleep(self.bear.poll_seconds)
        best = self.store.best()
        if best:
            log.info("Best: trial %s score %.4f %s", best["trial"], best["score"],
                     {n: best[n] for n in self.space.names})
        return best

    def stop_reason(self) -> str | None:
        target = self.camp.get("target_score")
        best = self.store.best()
        if target is not None and best and best["score"] >= float(target):
            return f"target score {target} reached (trial {best['trial']}, {best['score']:.4f})"
        streak = 0
        for r in reversed(self.store.rows):
            if r["status"] in ("submitted", "printing"):
                continue
            if r["status"] in ("timeout", "error"):
                streak += 1
            else:
                break
        if streak >= int(self.camp["max_consecutive_failures"]):
            return f"{streak} prints in a row timed out; check BEAR"
        if self.store.pending():
            return None
        n_init_done = self.store.count("initial", ("done", "failed", "timeout", "error"))
        if n_init_done < int(self.camp["n_initial"]):
            return None
        stale, n_bo = self.trials_without_improvement()
        patience = int(self.camp["patience"])
        if stale >= patience and best:
            return (f"converged: best score {best['score']:.4f} (trial {best['trial']}) "
                    f"not improved in the last {patience} BO trials")
        cap = self.camp.get("max_iterations")
        if cap is not None and n_bo >= int(cap):
            return f"max_iterations reached ({n_bo} BO trials) before convergence"
        return None

    def trials_without_improvement(self) -> tuple[int, int]:
        """(scored BO trials since the best score last improved, scored BO trials in total).

        Trials are taken in order; the running best starts from the initial design.
        A BO trial improves the best only if it beats it by more than min_improvement.
        """
        min_imp = float(self.camp.get("min_improvement") or 0.0)
        best = None
        stale = n_bo = 0
        for r in self.store.rows:
            if r["status"] not in ("done", "failed") or r["score"] is None:
                continue
            if r["phase"] != "bo":
                best = r["score"] if best is None else max(best, r["score"])
                continue
            n_bo += 1
            if best is None or r["score"] > best + min_imp:
                best = r["score"]
                stale = 0
            else:
                stale += 1
        return stale, n_bo

    # ----- queueing ----------------------------------------------------------
    def queue_next(self) -> None:
        n_init = int(self.camp["n_initial"])
        queued_init = self.store.count("initial")
        if queued_init < n_init:
            design = initial_design(self.space, n_init, int(self.camp["seed"]))
            for values in design[queued_init:]:
                self.submit(values, phase="initial")
            return
        scored = self.store.scored()
        if len(scored) < 2:
            raise RuntimeError("fewer than 2 scored trials after the initial design; cannot fit a GP")
        x = self.space.rows_to_unit(scored)
        opt = self.cfg["optimizer"]
        y = optimizer.transform_y([r["score"] for r in scored], opt["y_transform"], float(opt["atanh_scale"]))
        u, mean, std = optimizer.suggest(x, y, opt["acquisition"], float(opt["ucb_beta"]),
                                         int(opt["num_restarts"]), int(opt["raw_samples"]),
                                         seed=int(self.camp["seed"]) + len(self.store.rows))
        values = self.space.from_unit(u)
        log.info("GP on %d trials suggests %s (predicted y %.4f +/- %.4f)", len(scored), values, mean, std)
        self.submit(values, phase="bo", pred_mean=mean, pred_std=std)

    def submit(self, values: dict, phase: str, pred_mean=None, pred_std=None) -> dict:
        b, sl = self.cfg["bear"], self.cfg["slicing"]
        rid = self.bear.next_request_id(b.get("request_id_start"), reserved=self.store.request_ids())
        files = self.dir / "files"
        ini = slicer.write_ini(sl["base_ini"], files / f"req{rid}.ini", self.space, values)
        gcode = None
        if sl["mode"] == "local":
            gcode = slicer.slice_local(sl["slicer"], sl["slicer_exe"], sl["stl"], ini, files / f"req{rid}.gcode")
        # Record the trial before the request exists, so a crash in between is
        # repaired on resume (_send re-sends requests BEAR has never seen).
        row = self.store.add(phase=phase, request_id=rid, status="submitted", ini_path=str(ini),
                             gcode_path=str(gcode) if gcode else None,
                             pred_mean=pred_mean, pred_std=pred_std, **values)
        self._send(row)
        log.info("Trial %d (%s) -> request%d %s", row["trial"], phase, rid, values)
        return row

    def _send(self, row: dict) -> None:
        if self.cfg["slicing"]["mode"] == "local":
            self.bear.submit(row["request_id"], gcode_path=row["gcode_path"])
        else:
            self.bear.submit(row["request_id"], stl_path=self.cfg["slicing"]["stl"], ini_path=row["ini_path"])

    # ----- results -----------------------------------------------------------
    def poll_pending(self) -> None:
        log_map = None
        for row in self.store.pending():
            if row["bear_id"] is None:
                log_map = self.bear.read_log() if log_map is None else log_map
                bear_id = log_map.get(row["request_id"])
                if bear_id is None:
                    # BEAR appends to LogP before deleting the request file, so
                    # "no file and not in the log" means the request was never written.
                    # The log is re-read here because BEAR may have just taken it.
                    if (not self.bear.request_path(row["request_id"]).exists()
                            and self.bear.bear_id_for(row["request_id"]) is None):
                        log.warning("Trial %d: request%d missing at BEAR; re-sending",
                                    row["trial"], row["request_id"])
                        self._send(row)
                    continue  # still queued at BEAR; no timeout while waiting in line
                self.store.update(row, bear_id=bear_id, status="printing", picked_at=now())
                log.info("Trial %d: request%d picked up as BearID%d", row["trial"], row["request_id"], bear_id)

            photo = self.bear.photo_ready(row["bear_id"])
            if photo is not None:
                try:
                    self._score(row, photo)
                except Exception as exc:  # unreadable photo, crop outside image, ...
                    self.store.update(row, status="error", photo_path=str(photo), finished_at=now(),
                                      note=f"scoring failed: {exc}")
                    log.error("Trial %d: scoring BearID%d failed: %s", row["trial"], row["bear_id"], exc)
            elif datetime.now() - datetime.fromisoformat(row["picked_at"]) > self.timeout:
                self.store.update(row, status="timeout", finished_at=now(),
                                  note=f"no Post photo within {self.timeout}")
                log.warning("Trial %d: BearID%d timed out", row["trial"], row["bear_id"])

    def _score(self, row: dict, photo) -> None:
        failed = self.bear.failed_flag(row["bear_id"])
        failure_score = self.cfg["scoring"].get("failure_score")
        values = {n: row[n] for n in self.space.names}
        if failed and failure_score is not None:
            score, note = float(failure_score), "BEAR Failed=1; failure_score used"
        else:
            if _takes_values(self.scorer):
                score = float(self.scorer.score(photo, values))
            else:
                score = float(self.scorer.score(photo))
            note = "BEAR Failed=1" if failed else None
        self.store.update(row, status="failed" if failed else "done", score=score,
                          photo_path=str(photo), finished_at=now(), note=note)
        log.info("Trial %d: BearID%d score %.4f%s", row["trial"], row["bear_id"], score,
                 " (failed)" if failed else "")

    # ----- reporting ---------------------------------------------------------
    def summary(self) -> str:
        lines = [f"Campaign {self.camp['name']}  ({self.dir})"]
        header = ["trial", "phase", "request_id", "bear_id", "status"] + self.space.names + ["score"]
        lines.append("  ".join(f"{h:>10}" for h in header))
        for r in self.store.rows:
            cells = []
            for h in header:
                v = r.get(h)
                cells.append(f"{v:>10.4g}" if isinstance(v, float) else f"{'' if v is None else v:>10}")
            lines.append("  ".join(cells))
        best = self.store.best()
        if best:
            lines.append(f"best: trial {best['trial']} score {best['score']:.4f}")
        return "\n".join(lines)


def _takes_values(scorer) -> bool:
    return getattr(scorer, "uses_parameters", False)


def loo_report(runner: CampaignRunner):
    """Leave-one-out check of the GP on the current scored trials: (true, predicted)."""
    scored = runner.store.scored()
    opt = runner.cfg["optimizer"]
    x = runner.space.rows_to_unit(scored)
    y = optimizer.transform_y([r["score"] for r in scored], opt["y_transform"], float(opt["atanh_scale"]))
    return y, optimizer.leave_one_out(x, np.asarray(y))
