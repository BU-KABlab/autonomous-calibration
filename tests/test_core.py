import csv

import numpy as np
import pytest

from autocal.bear import REQUEST_COLUMNS, BearInterface
from autocal.params import ParameterSpace
from autocal.slicer import apply_parameters

SPEC = {
    "print_speed": {
        "low": 40, "high": 120, "decimals": 0, "log": True,
        "ini_keys": ["perimeter_speed", "infill_speed"],
    },
    "nozzle_temperature": {
        "low": 200, "high": 260, "decimals": 0,
        "ini_keys": ["temperature", "first_layer_temperature"],
        "patch_start_gcode_temp": True,
    },
    "extrusion_multiplier": {"low": 0.6, "high": 1.4, "decimals": 2, "ini_keys": ["extrusion_multiplier"]},
}

REQUEST_FIELDS = {
    "NozzleSize": 0.5, "Nozzle": 1, "FilamentType": "PLA", "Photo": "11000", "RemovalTemp": 30,
    "Weigh": 0, "Instron": 0, "InstronFolder": "NaN", "InstronFile": "NaN", "InstronSubFolder": "NaN",
    "Storage": 0,
}


def test_unit_mapping_roundtrip_including_log():
    space = ParameterSpace(SPEC)
    values = {"print_speed": 69, "nozzle_temperature": 241, "extrusion_multiplier": 1.32}
    assert space.from_unit(space.to_unit(values)) == values
    assert space.from_unit([0.5, 0.5, 0.5])["print_speed"] == 69  # geometric midpoint of 40..120


def test_apply_parameters_sets_keys_and_start_gcode():
    space = ParameterSpace(SPEC)
    base = ("perimeter_speed = 15\ninfill_speed = 80\ntemperature = 250,250\n"
            "first_layer_temperature = 250,250\nextrusion_multiplier = 1,1\n"
            "start_gcode = G28\\nM190 S80\\nM109 S250 ; heat\\nG92 E0\n")
    values = {"print_speed": 55, "nozzle_temperature": 241, "extrusion_multiplier": 1.32}
    out = apply_parameters(base, space, values)
    assert "perimeter_speed = 55\n" in out and "infill_speed = 55\n" in out
    assert "temperature = 241,241\n" in out and "first_layer_temperature = 241,241\n" in out
    assert "extrusion_multiplier = 1.32,1.32\n" in out
    assert "M109 S241" in out and "M190 S80" in out  # bed command untouched


def test_apply_parameters_reports_missing_keys():
    values = {"print_speed": 50, "nozzle_temperature": 230, "extrusion_multiplier": 1.0}
    with pytest.raises(KeyError):
        apply_parameters("temperature = 250\n", ParameterSpace(SPEC), values)


def test_request_file_and_log(tmp_path):
    bear = BearInterface(tmp_path, 5, REQUEST_FIELDS, settle_seconds=0)
    bear.schedule_dir.mkdir(parents=True)
    bear.log_path.write_text("RequestID,BearID\n10,500\n12,502\n")
    rid = bear.next_request_id()
    assert rid == 13
    path = bear.submit(rid, stl_path="a.stl", ini_path="b.ini")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == REQUEST_COLUMNS
    assert rows[0]["RequestID"] == "13" and rows[0]["GcodePath"] == "NaN" and rows[0]["SelectedPrinter"] == "5"
    assert not any("autocal" in p.name for p in bear.schedule_dir.iterdir())  # no temp file left
    assert bear.next_request_id() == 14  # pending request counts as used
    with pytest.raises(ValueError):
        bear.submit(12)
    assert bear.bear_id_for(10) == 500


def test_optimizer_suggests_point_in_unit_cube():
    from autocal import optimizer

    def objective(u):
        return np.exp(-np.sum(((u - np.array([0.3, 0.7])) / 0.3) ** 2, axis=-1))

    x = np.random.default_rng(0).random((12, 2))
    u, mean, std = optimizer.suggest(x, objective(x), seed=0)
    assert u.shape == (2,) and np.all((0 <= u) & (u <= 1)) and std >= 0
