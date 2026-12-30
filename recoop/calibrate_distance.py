"""Conservative, class-wise distance correction for fused ReCoOP outputs.

Fit only on a training-side calibration split. Freeze the resulting JSON before
using it on test predictions. No files or labels are looked up during fitting.

For positive predicted and actual distances p and y, scaling by s gives
    |s*p - y|     = p       * |s - y/p|
    |s*p - y| / y = (p / y) * |s - y/p|.
Thus the two absolute-error optima are weighted medians of the same ratios.
Move from 1 only when both losses prefer the same direction. Choose the closer
optimum, cap its move to 10%, then shrink the move by n_eff / (n_eff + 64).
n_eff is the effective clip count from matched-frame counts per clip. A class
seen in a single long recording should not get 50 independent votes of support.

The continuous MAE and RDE on calibration pairs cannot increase by convexity.
This is not a guarantee for held-out data, rounded centimetres, or F20. Report
all three on the fixed evaluation set. This is a local post-processing rule,
not part of the authors' original system.
"""

import json
from pathlib import Path

import numpy as np


VERSION = "recoop-distance-scale-v1"
SHRINK_CLIPS = 64.0
MAX_CHANGE = 0.10
N_CLASSES = 13


def _predictions(pred):
    a = np.asarray(pred)
    if a.ndim != 4 or a.shape[1:] != (50, N_CLASSES, 5):
        raise ValueError("Expected predictions [N,50,13,5]")
    if a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("Predictions must be finite floating-point values")
    if (a[..., 4] < 0).any():
        raise ValueError("ReCoOP distances must be nonnegative metres")
    return a


def _nearest_median(sorted_ratios, weights):
    """Choose the point nearest 1 if the weighted median is not unique."""
    cdf = np.cumsum(weights, dtype=np.float64)
    mid = cdf[-1] / 2
    left = np.searchsorted(cdf, mid, side="left")
    right = np.searchsorted(cdf, mid, side="right")
    return float(np.clip(1.0, sorted_ratios[left], sorted_ratios[right]))


def _class_stats(p, y, mask):
    counts = mask.sum(axis=1).astype(np.float64)
    n = int(counts.sum())
    row = dict(pairs=n, clips=int(np.count_nonzero(counts)), effective_clips=0.0,
               mae_optimum=None, rde_optimum=None, scale=1.0)
    if not n:
        return row
    eff = n * n / float(counts @ counts)
    guess = p[mask].astype(np.float64)
    actual = y[mask].astype(np.float64)
    ratios = actual / guess
    order = ratios.argsort(kind="stable")
    a = _nearest_median(ratios[order], guess[order])
    b = _nearest_median(ratios[order], (guess / actual)[order])
    # Middle of {1, a, b} is the nearest common descent endpoint.
    nearest = sorted([1.0, a, b])[1]
    step = float(np.clip(nearest - 1.0, -MAX_CHANGE, MAX_CHANGE))
    s = 1.0 + step * eff / (eff + SHRINK_CLIPS)
    row.update(effective_clips=eff, mae_optimum=a, rde_optimum=b, scale=s)
    return row


def fit_distance(pred, truth):
    """Return a JSON-ready dict. truth[N,50,13] is in metres, zero if ambiguous.

    pred[...,0:2] are the two activity probabilities, pred[...,2:4] the
    direction, and pred[...,4] the predicted distance in metres. Only true
    single-source labels with mean branch probability > 0.5 enter the fit.
    Zero predictions contain no scale information and are left unchanged.
    """
    a = _predictions(pred)
    truth = np.asarray(truth)
    if (truth.shape != a.shape[:3] or truth.dtype.kind not in "fiu"
            or not np.isfinite(truth).all() or (truth < 0).any()):
        raise ValueError("Expected nonnegative, finite training labels [N,50,13]")
    stats = []
    for k in range(N_CLASSES):
        p, y = a[:, :, k, 4], truth[:, :, k]
        detected = (a[:, :, k, 0] + a[:, :, k, 1]) > 1.0
        stats.append(_class_stats(p, y, detected & (y > 0) & (p > 0)))
    return dict(version=VERSION, fit_clips=len(a), shrink_clips=SHRINK_CLIPS,
                max_change=MAX_CHANGE, activity_threshold=0.5, classes=stats)


def _factors(params):
    if not isinstance(params, dict) or params.get("version") != VERSION:
        raise ValueError("Unsupported distance correction")
    try:
        s = np.asarray([row["scale"] for row in params["classes"]], dtype=np.float64)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Invalid distance coefficients") from exc
    if (s.shape != (N_CLASSES,) or not np.isfinite(s).all()
            or np.any(s < 1 - MAX_CHANGE) or np.any(s > 1 + MAX_CHANGE)):
        raise ValueError("Expected 13 distance factors in [0.90, 1.10]")
    return s


def apply_distance(pred, params):
    """Return a new prediction array, changing only distances. No labels required."""
    out = _predictions(pred).copy()
    out[..., 4] *= _factors(params).astype(out.dtype)
    return out


def save_distance(path, params):
    """Save a calibrated parameter set with class supports and fixed rule settings."""
    _factors(params)
    Path(path).write_text(json.dumps(params, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def load_distance(path):
    params = json.loads(Path(path).read_text(encoding="utf-8"))
    _factors(params)
    return params
