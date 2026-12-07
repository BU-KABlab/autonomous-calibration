"""Gaussian-process Bayesian optimization (BoTorch), one suggestion at a time.

Inputs are the unit-cube coordinates from ParameterSpace (same mapping both
ways). Outputs are optionally atanh-transformed and then standardized inside
the model. Everything runs in float64.
"""

from __future__ import annotations

import numpy as np
import torch
from botorch.acquisition import ExpectedImprovement, UpperConfidenceBound
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

try:
    from botorch.acquisition import LogExpectedImprovement
except ImportError:  # older BoTorch
    LogExpectedImprovement = None

# float64 is set per tensor, never via torch.set_default_dtype: a global default
# would also turn the torchvision ResNet weights used for scoring into float64.
DTYPE = torch.float64


def transform_y(scores, kind: str = "none", scale: float = 1.0) -> np.ndarray:
    y = np.asarray(scores, dtype=float)
    if kind == "atanh":
        z = scale * y
        if np.any(np.abs(z) >= 1):
            raise ValueError(f"atanh_scale={scale} pushes |scale*score| >= 1 (max score {y.max():.3f})")
        return np.arctanh(z)
    return y


def fit_gp(x_unit: np.ndarray, y: np.ndarray) -> SingleTaskGP:
    X = torch.as_tensor(x_unit, dtype=torch.float64)
    Y = torch.as_tensor(y, dtype=torch.float64).reshape(-1, 1)
    model = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def suggest(x_unit: np.ndarray, y: np.ndarray, acquisition: str = "logei", ucb_beta: float = 2.0,
            num_restarts: int = 10, raw_samples: int = 256, seed: int | None = None):
    """Return (next point in unit cube, predicted mean, predicted std) in y units."""
    if seed is not None:
        torch.manual_seed(seed)
    model = fit_gp(x_unit, y)
    best_f = float(np.max(y))
    if acquisition == "ucb":
        acqf = UpperConfidenceBound(model, beta=ucb_beta)
    elif acquisition == "logei" and LogExpectedImprovement is not None:
        acqf = LogExpectedImprovement(model, best_f=best_f)
    else:
        acqf = ExpectedImprovement(model, best_f=best_f)
    d = x_unit.shape[1]
    bounds = torch.stack([torch.zeros(d, dtype=DTYPE), torch.ones(d, dtype=DTYPE)])
    cand, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=num_restarts, raw_samples=raw_samples)
    mean, std = predict(model, cand.detach().numpy())
    return cand.detach().numpy()[0], float(mean[0]), float(std[0])


def predict(model: SingleTaskGP, x_unit: np.ndarray):
    with torch.no_grad():
        post = model.posterior(torch.as_tensor(x_unit, dtype=torch.float64))
        return post.mean.squeeze(-1).numpy(), post.variance.clamp_min(0).sqrt().squeeze(-1).numpy()


def leave_one_out(x_unit: np.ndarray, y: np.ndarray):
    """LOO predictions (mean per left-out point) for model checking."""
    preds = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        model = fit_gp(x_unit[keep], y[keep])
        preds.append(float(predict(model, x_unit[i:i + 1])[0][0]))
    return np.array(preds)
