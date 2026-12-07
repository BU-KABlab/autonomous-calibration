"""Campaign configuration: load a YAML file, fill defaults, resolve paths."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "campaign": {
        "seed": 0,
        "n_initial": 10,
        # Convergence: stop when the best score has not improved (by more than
        # min_improvement) over the last `patience` scored BO trials.
        "patience": 5,
        "min_improvement": 0.0,
        "max_iterations": None,  # optional hard cap on BO trials; None = no cap
        "target_score": None,  # optional: stop once a score >= this is observed
        "max_consecutive_failures": 3,
    },
    "slicing": {
        "mode": "local",  # "local": slice here, send gcode | "bear": send STL+INI, BEAR slices (Slic3r 1.3 only)
        "slicer": "prusaslicer",  # "prusaslicer" | "slic3r"
        "slicer_exe": "C:/Program Files/Prusa3D/PrusaSlicer/prusa-slicer-console.exe",
    },
    "bear": {
        "data_path": None,  # BEAR data root (contains schedule/, pictures/, MetaData/)
        "printer": 5,
        "request_id_start": None,  # None: next free ID after everything in schedule/P<n>
        "photo_position": 2,
        "poll_seconds": 60,
        "timeout_hours": 8,
        "request": {
            "NozzleSize": 0.5,
            "Nozzle": 1,
            "FilamentType": "PLA",
            "Photo": "11000",
            "RemovalTemp": None,  # None: read from the final M140 S<temp> in the base INI end_gcode
            "Weigh": 0,
            "Instron": 0,
            "InstronFolder": "NaN",
            "InstronFile": "NaN",
            "InstronSubFolder": "NaN",
            "Storage": 0,
        },
    },
    "scoring": {
        "backend": "keras",  # "keras" (TensorFlow) or "torch" (torchvision)
        "method": "resize",  # "resize" | "patch" | "center"
        "patch_size": 224,
        "patch_stride": 112,
        "enhance": False,  # denoise + CLAHE + sharpen before feature extraction
        "failure_score": None,  # score for prints BEAR marks Failed=1; None = score their photo as usual
    },
    "optimizer": {
        "acquisition": "logei",  # "logei" | "ei" | "ucb"
        "ucb_beta": 2.0,
        "y_transform": "none",  # "none" | "atanh"
        "atanh_scale": 1.0,  # y = atanh(scale * score); scale * max score must stay < 1
        "num_restarts": 10,
        "raw_samples": 256,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = _merge(DEFAULTS, raw)
    cfg["_config_path"] = str(path.resolve())
    _resolve_relative_paths(cfg, path.resolve().parent)
    validate(cfg)
    return cfg


_PATH_KEYS = [("campaign", "output_dir"), ("slicing", "base_ini"), ("slicing", "stl"),
              ("scoring", "reference_image"), ("bear", "data_path")]


def _resolve_relative_paths(cfg: dict, base: Path) -> None:
    """Relative file paths in the config are taken relative to the config file."""
    for section, key in _PATH_KEYS:
        value = cfg.get(section, {}).get(key)
        if isinstance(value, str) and value and not Path(value).is_absolute():
            resolved = (base / value).resolve().as_posix()
            cfg[section][key] = resolved + ("/" if value.endswith(("/", "\\")) else "")


def validate(cfg: dict) -> None:
    camp = cfg["campaign"]
    for key in ("name", "output_dir"):
        if not camp.get(key):
            raise ConfigError(f"campaign.{key} is required")
    if int(camp["n_initial"]) < 2:
        raise ConfigError("campaign.n_initial must be >= 2 to fit a GP")
    if int(camp["patience"]) < 1:
        raise ConfigError("campaign.patience must be >= 1")
    if "n_iterations" in camp:
        raise ConfigError("campaign.n_iterations was replaced by patience (convergence) and max_iterations (cap)")

    params = cfg.get("parameters")
    if not params:
        raise ConfigError("parameters: at least one parameter is required")
    for name, p in params.items():
        for key in ("low", "high", "ini_keys"):
            if key not in p:
                raise ConfigError(f"parameters.{name}.{key} is required")
        if not float(p["low"]) < float(p["high"]):
            raise ConfigError(f"parameters.{name}: low must be < high")
        if p.get("log") and float(p["low"]) <= 0:
            raise ConfigError(f"parameters.{name}: log scale needs low > 0")

    sl = cfg["slicing"]
    for key in ("base_ini", "stl"):
        if not sl.get(key):
            raise ConfigError(f"slicing.{key} is required")
    if sl["mode"] not in ("bear", "local"):
        raise ConfigError("slicing.mode must be 'bear' or 'local'")
    if sl["slicer"] not in ("prusaslicer", "slic3r"):
        raise ConfigError("slicing.slicer must be 'prusaslicer' or 'slic3r'")
    if sl["mode"] == "bear" and sl["slicer"] != "slic3r":
        raise ConfigError("slicing.mode 'bear' slices with BEAR's built-in Slic3r 1.3; "
                          "use mode 'local' for PrusaSlicer INIs")

    b = cfg["bear"]
    if not b.get("data_path"):
        raise ConfigError("bear.data_path is required")
    mask = str(b["request"].get("Photo", ""))
    pos = int(b["photo_position"])
    if not re.fullmatch(r"[01]+", mask) or mask[0] != "1":
        # BEAR reads the request CSV with MATLAB readtable, which parses Photo as a
        # number: a leading 0 is dropped and every photo position shifts.
        raise ConfigError(f"bear.request.Photo '{mask}' must be 0/1 digits starting with 1")
    if len(mask) < pos or mask[pos - 1] != "1":
        raise ConfigError(f"bear.request.Photo '{mask}' does not take position {pos} (bear.photo_position)")
    _resolve_removal_temp(cfg)

    sc = cfg["scoring"]
    if not sc.get("reference_image"):
        raise ConfigError("scoring.reference_image is required")
    crop = sc.get("crop")
    if not (isinstance(crop, (list, tuple)) and len(crop) == 4):
        raise ConfigError("scoring.crop must be [x, y, w, h]")
    if sc["backend"] not in ("keras", "torch"):
        raise ConfigError("scoring.backend must be 'keras' or 'torch'")
    if sc["method"] not in ("resize", "patch", "center"):
        raise ConfigError("scoring.method must be 'resize', 'patch' or 'center'")

    opt = cfg["optimizer"]
    if opt["acquisition"] not in ("logei", "ei", "ucb"):
        raise ConfigError("optimizer.acquisition must be 'logei', 'ei' or 'ucb'")
    if opt["y_transform"] not in ("none", "atanh"):
        raise ConfigError("optimizer.y_transform must be 'none' or 'atanh'")


def end_gcode_bed_temp(ini_path: str | Path) -> float | None:
    """Last M140 S<temp> in end_gcode of a Slic3r INI (the bed temp after printing)."""
    for line in Path(ini_path).read_text(encoding="latin-1").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "end_gcode":
            temps = re.findall(r"M140\s+S(\d+(?:\.\d+)?)", value)
            return float(temps[-1]) if temps else None
    return None


def _resolve_removal_temp(cfg: dict) -> None:
    """BEAR moves on to part removal only when |bed - RemovalTemp| < 5 C
    (BEAR's printer status check). If RemovalTemp disagrees with the bed temperature the
    end_gcode leaves, the printer waits forever, so the two must match."""
    req = cfg["bear"]["request"]
    base_ini = cfg["slicing"]["base_ini"]
    try:
        bed = end_gcode_bed_temp(base_ini)
    except OSError as exc:
        raise ConfigError(f"cannot read slicing.base_ini: {exc}") from exc
    if req.get("RemovalTemp") is None:
        if bed is None:
            raise ConfigError("bear.request.RemovalTemp is not set and the base INI end_gcode has no M140 S<temp>")
        req["RemovalTemp"] = int(bed) if float(bed).is_integer() else bed
    elif bed is not None and abs(float(req["RemovalTemp"]) - bed) >= 5:
        raise ConfigError(f"bear.request.RemovalTemp={req['RemovalTemp']} but the base INI end_gcode sets the bed "
                          f"to {bed:g} C; BEAR would never reach removal temperature")


def campaign_dir(cfg: dict) -> Path:
    return Path(cfg["campaign"]["output_dir"]) / cfg["campaign"]["name"]
