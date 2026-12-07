"""Slicer configuration for each print.

Writes a Slic3r INI with the suggested parameters applied to a base INI and,
in "local" mode, slices the STL to gcode here so BEAR only copies the file.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .params import ParameterSpace

# No \b before M: in Slic3r INIs commands are joined by a literal "\n", so "M109"
# follows the letter "n" and a word boundary would never match.
_TEMP_CMD = re.compile(r"(M10[49])(\s+)S\d+(\.\d+)?")


def _format(value) -> str:
    if isinstance(value, float):
        text = f"{value:.4f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


def apply_parameters(base_ini_text: str, space: ParameterSpace, values: dict) -> str:
    """Return the INI text with every parameter's keys set to its value.

    Per-extruder values ("250,250") keep their element count. For parameters
    flagged patch_start_gcode_temp, hard-coded M104/M109 S<temp> in start_gcode
    are rewritten too; otherwise Slic3r keeps the start_gcode temperature and
    the nozzle never reaches the requested value.
    """
    targets: dict[str, str] = {}
    temp_value = None
    for p in space.params:
        for key in p.ini_keys:
            targets[key] = _format(values[p.name])
        if p.patch_start_gcode_temp:
            temp_value = _format(values[p.name])

    seen: set[str] = set()
    out_lines = []
    for line in base_ini_text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        key, sep, old = body.partition("=")
        key = key.strip()
        if sep and key in targets:
            n = len(old.split(",")) if "," in old else 1
            body = f"{key} = " + ",".join([targets[key]] * n)
            seen.add(key)
        elif sep and key == "start_gcode" and temp_value is not None:
            body = _TEMP_CMD.sub(lambda m: f"{m.group(1)}{m.group(2)}S{temp_value}", body)
        out_lines.append(body + ending)

    missing = set(targets) - seen
    if missing:
        raise KeyError(f"keys not found in base INI: {sorted(missing)}")
    return "".join(out_lines)


def write_ini(base_ini: str | Path, out_path: str | Path, space: ParameterSpace, values: dict) -> Path:
    base_text = Path(base_ini).read_text(encoding="latin-1")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="latin-1", newline="") as fh:
        fh.write(apply_parameters(base_text, space, values))
    return out_path


def slice_local(slicer: str, exe: str, stl: str | Path, ini: str | Path, gcode_out: str | Path) -> Path:
    """Slice with PrusaSlicer or Slic3r 1.3 CLI. Raises if no gcode is produced."""
    gcode_out = Path(gcode_out)
    gcode_out.parent.mkdir(parents=True, exist_ok=True)
    if gcode_out.exists():
        gcode_out.unlink()
    if slicer == "prusaslicer":
        cmd = [exe, "--export-gcode", "--load", str(ini), "--output", str(gcode_out), str(stl)]
    else:
        cmd = [exe, str(stl), "--load", str(ini), "--output", str(gcode_out)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0 or not gcode_out.exists() or gcode_out.stat().st_size == 0:
        raise RuntimeError(f"{slicer} failed ({result.returncode}): {(result.stderr or result.stdout).strip()}")
    return gcode_out
