"""File-based interface to BEAR's external-request mode (STL_Mode 15).

Protocol (implemented on the BEAR side by its MATLAB controller):
  1. We write   <data_path>/schedule/P<n>/request<RequestID>.csv
  2. BEAR (printer n in STL_Mode 15) loads the first file whose name contains
     "request" and matches its nozzle/filament, deletes it, and appends
     "<RequestID>,<BearID>" to schedule/P<n>/LogP<n>.csv.
  3. BEAR prints (GcodePath if given, else slices STL_Path with INI_Path),
     waits for RemovalTemp, takes photos at the positions set in Photo, and
     saves them as <data_path>/pictures/BearID<id>_Post_Pos<k>.png
  4. Metadata is in <data_path>/MetaData/BearID<id>.csv (column Failed).
"""

from __future__ import annotations

import csv
import os
import re
import time
from pathlib import Path

REQUEST_COLUMNS = [
    "BearID", "SelectedPrinter", "RequestID", "STL_Path", "INI_Path", "GcodePath",
    "NozzleSize", "Nozzle", "FilamentType", "Photo", "RemovalTemp", "Weigh",
    "Instron", "InstronFolder", "InstronFile", "InstronSubFolder", "Storage",
]

_REQUEST_FILE = re.compile(r"request(\d+)\.csv$", re.IGNORECASE)


class BearInterface:
    def __init__(self, data_path: str, printer: int, request_fields: dict,
                 photo_position: int = 2, poll_seconds: float = 60, settle_seconds: float = 5):
        self.settle_seconds = float(settle_seconds)
        self.data_path = Path(data_path)
        self.printer = int(printer)
        self.request_fields = dict(request_fields)
        self.photo_position = int(photo_position)
        self.poll_seconds = float(poll_seconds)

    # ----- paths -------------------------------------------------------------
    @property
    def schedule_dir(self) -> Path:
        return self.data_path / "schedule" / f"P{self.printer}"

    @property
    def log_path(self) -> Path:
        return self.schedule_dir / f"LogP{self.printer}.csv"

    def request_path(self, request_id: int) -> Path:
        return self.schedule_dir / f"request{request_id}.csv"

    def photo_path(self, bear_id: int) -> Path:
        return self.data_path / "pictures" / f"BearID{bear_id}_Post_Pos{self.photo_position}.png"

    def metadata_path(self, bear_id: int) -> Path:
        return self.data_path / "MetaData" / f"BearID{bear_id}.csv"

    # ----- request IDs -------------------------------------------------------
    def read_log(self) -> dict[int, int]:
        """RequestID -> BearID from LogP<n>.csv (header optional; last entry wins)."""
        mapping: dict[int, int] = {}
        if not self.log_path.exists():
            return mapping
        with open(self.log_path, newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.reader(fh):
                if len(row) < 2:
                    continue
                try:
                    mapping[int(float(row[0]))] = int(float(row[1]))
                except ValueError:
                    continue  # header or junk line
        return mapping

    def pending_request_ids(self) -> set[int]:
        ids = set()
        if self.schedule_dir.exists():
            for f in self.schedule_dir.iterdir():
                m = _REQUEST_FILE.search(f.name)
                if m:
                    ids.add(int(m.group(1)))
        return ids

    def next_request_id(self, floor: int | None = None, reserved: set[int] | None = None) -> int:
        used = set(self.read_log()) | self.pending_request_ids() | set(reserved or ())
        candidate = max(used, default=0) + 1
        if floor is not None:
            candidate = max(candidate, int(floor))
        while candidate in used:
            candidate += 1
        return candidate

    # ----- submit ------------------------------------------------------------
    def submit(self, request_id: int, stl_path=None, ini_path=None, gcode_path=None) -> Path:
        """Write request<ID>.csv atomically (BEAR must never read a half-written file)."""
        if request_id in self.pending_request_ids() or request_id in self.read_log():
            raise ValueError(f"RequestID {request_id} already used on printer {self.printer}")
        row = dict(self.request_fields)
        row.update({
            "BearID": 0,
            "SelectedPrinter": self.printer,
            "RequestID": request_id,
            "STL_Path": _path_or_nan(stl_path),
            "INI_Path": _path_or_nan(ini_path),
            "GcodePath": _path_or_nan(gcode_path),
        })
        missing = [c for c in REQUEST_COLUMNS if c not in row]
        if missing:
            raise KeyError(f"bear.request is missing fields: {missing}")
        self.schedule_dir.mkdir(parents=True, exist_ok=True)
        final = self.request_path(request_id)
        # temp name must NOT contain "request": BEAR picks up any file whose name contains it
        tmp = self.schedule_dir / f".autocal_{request_id}.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=REQUEST_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(row)
        os.replace(tmp, final)
        return final

    def cancel(self, request_id: int) -> bool:
        """Remove a request BEAR has not picked up yet."""
        path = self.request_path(request_id)
        if path.exists():
            path.unlink()
            return True
        return False

    # ----- results -----------------------------------------------------------
    def bear_id_for(self, request_id: int) -> int | None:
        return self.read_log().get(int(request_id))

    def failed_flag(self, bear_id: int) -> bool | None:
        """Failed column of BEAR's metadata, or None if unavailable."""
        path = self.metadata_path(bear_id)
        if not path.exists():
            return None
        try:
            with open(path, newline="", encoding="utf-8", errors="replace") as fh:
                rows = list(csv.DictReader(fh))
            if rows and "Failed" in rows[0]:
                return float(rows[0]["Failed"] or 0) == 1
        except (OSError, ValueError):
            pass
        return None

    def photo_ready(self, bear_id: int) -> Path | None:
        """Photo path once it exists and its size has stopped changing."""
        path = self.photo_path(bear_id)
        if not path.exists():
            return None
        size = path.stat().st_size
        time.sleep(self.settle_seconds)
        if path.exists() and path.stat().st_size == size and size > 0:
            return path
        return None


def _path_or_nan(path) -> str:
    return "NaN" if path in (None, "") else str(path)
