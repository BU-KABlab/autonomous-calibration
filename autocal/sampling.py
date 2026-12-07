"""Initial design: Latin hypercube in the unit cube (scipy.stats.qmc)."""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from .params import ParameterSpace


def initial_design(space: ParameterSpace, n: int, seed: int) -> list[dict]:
    sampler = qmc.LatinHypercube(d=space.dim, seed=seed)
    unit = sampler.random(n)
    return [space.from_unit(u) for u in np.asarray(unit)]
