"""Parameter space: bounds, optional log scale, rounding, and unit-cube mapping.

The same mapping is used in both directions, so the GP always sees exactly the
values that were printed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Parameter:
    name: str
    low: float
    high: float
    decimals: int = 2
    log: bool = False
    ini_keys: list[str] = field(default_factory=list)
    patch_start_gcode_temp: bool = False

    def to_unit(self, value: float) -> float:
        if self.log:
            lo, hi, v = math.log(self.low), math.log(self.high), math.log(value)
        else:
            lo, hi, v = self.low, self.high, value
        return (v - lo) / (hi - lo)

    def from_unit(self, u: float) -> float:
        u = min(max(float(u), 0.0), 1.0)
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high)
            value = math.exp(lo + u * (hi - lo))
        else:
            value = self.low + u * (self.high - self.low)
        return self.round(value)

    def round(self, value: float) -> float:
        value = round(float(value), int(self.decimals))
        value = min(max(value, self.low), self.high)
        return int(value) if int(self.decimals) == 0 else value


class ParameterSpace:
    def __init__(self, spec: dict):
        self.params = [
            Parameter(
                name=name,
                low=float(p["low"]),
                high=float(p["high"]),
                decimals=int(p.get("decimals", 2)),
                log=bool(p.get("log", False)),
                ini_keys=list(p["ini_keys"]),
                patch_start_gcode_temp=bool(p.get("patch_start_gcode_temp", False)),
            )
            for name, p in spec.items()
        ]

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    @property
    def dim(self) -> int:
        return len(self.params)

    def to_unit(self, values: dict) -> np.ndarray:
        return np.array([p.to_unit(values[p.name]) for p in self.params], dtype=float)

    def from_unit(self, u) -> dict:
        return {p.name: p.from_unit(ui) for p, ui in zip(self.params, u, strict=True)}

    def rows_to_unit(self, rows: list[dict]) -> np.ndarray:
        return np.array([self.to_unit(r) for r in rows], dtype=float).reshape(-1, self.dim)

    def label(self, values: dict) -> str:
        return "_".join(f"{p.name}{values[p.name]}" for p in self.params)
