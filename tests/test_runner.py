"""Runner behaviour with a scripted fake BEAR: resume, re-send, failures, timeouts."""

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from autocal.bear import BearInterface
from autocal.config import DEFAULTS, ConfigError, _merge, validate
from autocal.params import ParameterSpace
from autocal.runner import CampaignRunner
from autocal.simulate import SyntheticScorer

BASE_INI = ("perimeter_speed = 15\ntemperature = 250,250\nfirst_layer_temperature = 250,250\n"
            "extrusion_multiplier = 1,1\nstart_gcode = G28\\nM109 S250\\n\n"
            "end_gcode = M104 S0\\nM84\\nM140 S30 ; bed\n")


def make_cfg(tmp_path: Path, **campaign):
    ini = tmp_path / "base.ini"
    ini.write_text(BASE_INI)
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"x")
    cfg = _merge(DEFAULTS, {
        "campaign": {"name": "t", "output_dir": str(tmp_path / "out"), "n_initial": 3, "patience": 2, **campaign},
        "parameters": {
            "print_speed": {"low": 40, "high": 120, "decimals": 0, "ini_keys": ["perimeter_speed"]},
            "nozzle_temperature": {"low": 200, "high": 260, "decimals": 0,
                                   "ini_keys": ["temperature", "first_layer_temperature"],
                                   "patch_start_gcode_temp": True},
            "extrusion_multiplier": {"low": 0.6, "high": 1.4, "decimals": 2, "ini_keys": ["extrusion_multiplier"]},
        },
        "slicing": {"mode": "bear", "slicer": "slic3r", "base_ini": str(ini), "stl": str(tmp_path / "part.stl")},
        "bear": {"data_path": str(tmp_path / "M"), "printer": 5, "timeout_hours": 1},
        "scoring": {"reference_image": str(ref), "crop": [0, 0, 1, 1]},
    })
    validate(cfg)
    return cfg


def make_runner(cfg):
    b = cfg["bear"]
    bear = BearInterface(b["data_path"], b["printer"], b["request"], b["photo_position"],
                         poll_seconds=0, settle_seconds=0)
    return CampaignRunner(cfg, bear=bear, scorer=SyntheticScorer(ParameterSpace(cfg["parameters"])))


def bear_pick(runner, rid, bear_id, failed=None, photo=True):
    """Do what BEAR does for one request: log it, delete the file, write outputs."""
    bear = runner.bear
    with open(bear.log_path, "a") as fh:
        fh.write(f"{rid},{bear_id}\n")
    bear.request_path(rid).unlink()
    if failed is not None:
        bear.metadata_path(bear_id).parent.mkdir(parents=True, exist_ok=True)
        bear.metadata_path(bear_id).write_text(f"BearID,Failed\n{bear_id},{int(failed)}\n")
    if photo:
        bear.photo_path(bear_id).parent.mkdir(parents=True, exist_ok=True)
        bear.photo_path(bear_id).write_bytes(b"png")


def test_removal_temp_from_end_gcode_and_mismatch(tmp_path):
    cfg = make_cfg(tmp_path)
    assert cfg["bear"]["request"]["RemovalTemp"] == 30
    cfg["bear"]["request"]["RemovalTemp"] = 80
    with pytest.raises(ConfigError):
        validate(cfg)


def test_bear_mode_requires_slic3r(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["slicing"]["slicer"] = "prusaslicer"
    with pytest.raises(ConfigError):
        validate(cfg)


def test_photo_mask_must_start_with_one(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["bear"]["request"]["Photo"] = "01000"
    with pytest.raises(ConfigError):
        validate(cfg)


class FixedScores:
    """Returns scores from a list in order (stands in for the image scorer)."""
    uses_parameters = True

    def __init__(self, scores):
        self.scores = list(scores)

    def score(self, photo, values):
        return self.scores.pop(0)


def run_scripted(tmp_path, scores, **campaign):
    """Run the loop with BEAR picking each request at once and the given score sequence."""
    cfg = make_cfg(tmp_path, **campaign)
    r = make_runner(cfg)
    r._scorer = FixedScores(scores)
    bear_id = 1000
    for _ in range(100):
        r.poll_pending()
        if r.stop_reason():
            return r
        if not r.store.pending():
            r.queue_next()
        for row in r.store.pending():
            if row["bear_id"] is None:
                bear_pick(r, row["request_id"], bear_id)
                bear_id += 1
    raise AssertionError("did not stop")


def test_converges_after_patience_bo_trials_without_improvement(tmp_path):
    # initial best 0.5; BO: 0.6 (improves), 0.7 (improves), then 0.65, 0.4, 0.69 -> 3 stale
    r = run_scripted(tmp_path, [0.3, 0.5, 0.4, 0.6, 0.7, 0.65, 0.4, 0.69, 0.1, 0.1], n_initial=3, patience=3)
    assert r.stop_reason().startswith("converged")
    assert r.store.best()["score"] == 0.7
    assert r.store.count("bo") == 5  # 2 improving + 3 stale, no more


def test_min_improvement_and_max_iterations(tmp_path):
    # every BO trial improves by only 0.001 < min_improvement -> counts as stale
    r = run_scripted(tmp_path, [0.5, 0.5, 0.5, 0.501, 0.502, 0.9], n_initial=3, patience=2,
                     min_improvement=0.01)
    assert r.stop_reason().startswith("converged") and r.store.count("bo") == 2
    (tmp_path / "b").mkdir()
    r = run_scripted(tmp_path / "b", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], n_initial=3, patience=5, max_iterations=3)
    assert r.stop_reason().startswith("max_iterations")


def test_full_cycle_failed_and_timeout(tmp_path):
    cfg = make_cfg(tmp_path, n_initial=3, patience=2)
    cfg["scoring"]["failure_score"] = 0.05
    r = make_runner(cfg)
    r.queue_next()
    rows = r.store.rows
    assert [x["status"] for x in rows] == ["submitted"] * 3
    ini_text = Path(rows[0]["ini_path"]).read_text()
    assert f"M109 S{rows[0]['nozzle_temperature']}" in ini_text

    bear_pick(r, rows[0]["request_id"], 500)
    bear_pick(r, rows[1]["request_id"], 501, failed=True)
    bear_pick(r, rows[2]["request_id"], 502, photo=False)
    r.poll_pending()
    assert rows[0]["status"] == "done" and rows[0]["submitted_at"]
    assert rows[1]["status"] == "failed" and rows[1]["score"] == 0.05
    assert rows[2]["status"] == "printing"

    rows[2]["picked_at"] = (datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds")
    r.poll_pending()
    assert rows[2]["status"] == "timeout"

    r.queue_next()  # GP on 2 scored trials -> first BO point
    assert rows[3]["phase"] == "bo" and rows[3]["pred_mean"] is not None
    bear_pick(r, rows[3]["request_id"], 503)
    r.poll_pending()
    r.queue_next()
    bear_pick(r, rows[4]["request_id"], 504)
    r.poll_pending()
    assert len(rows) == 5 and rows[4]["status"] == "done"


def test_resume_resends_unwritten_request(tmp_path):
    cfg = make_cfg(tmp_path)
    r = make_runner(cfg)
    r.queue_next()
    lost = r.store.rows[1]["request_id"]
    r.bear.request_path(lost).unlink()  # crash between recording the trial and writing the request

    r2 = make_runner(cfg)  # fresh process
    assert len(r2.store.rows) == 3
    r2.poll_pending()
    assert r2.bear.request_path(lost).exists()


def test_consecutive_timeouts_stop(tmp_path):
    cfg = make_cfg(tmp_path, max_consecutive_failures=2)
    r = make_runner(cfg)
    r.queue_next()
    for i, row in enumerate(r.store.rows[:2]):
        bear_pick(r, row["request_id"], 600 + i, photo=False)
    r.poll_pending()
    for row in r.store.rows[:2]:
        row["picked_at"] = (datetime.now() - timedelta(hours=2)).isoformat(timespec="seconds")
    r.poll_pending()
    assert "timed out" in (r.stop_reason() or "")
