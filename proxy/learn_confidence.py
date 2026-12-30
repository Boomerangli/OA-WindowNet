"""Shared, frame-level confidence model for the fixed ReCoOP direction.

fit(views, truth, base_az, sector, seed=202603) returns a joblib-ready dict.
predict(model, views, base_az, sector) returns float32 [N,50,13] probabilities.
The target is class presence AND folded azimuth error <=20 degrees, with any
same-class source allowed. There is no range criterion. The model cannot
choose a different direction, assign multiple tracks or set a threshold.

Fit on training-room predictions only. The caller must ensure auxiliary
sector predictions are out of room for every fitting example and perform
outer validation. No file, split, room ID, reference count, or source label
is used to construct a feature or to select the fitted row subset.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


VERSION = "recoop-hit-confidence-v1"
ANGLES = np.arange(-90, 91, 5, dtype=np.float32)
BATCH = 40
MAX_ROWS = 250_000
THREADS = 8
ACTIVITY_FLOOR = 0.05
SECTOR_FLOOR = 0.20


def _check(views, base_az, sector):
    if not isinstance(views, np.ndarray) or views.shape != (len(views), 3, 2, 50, 13, 5):
        raise ValueError("Expected ReCoOP [N,3,2,50,13,5] views at 0,-3,+3 dB")
    shape = (len(views), 50, 13)
    if not isinstance(base_az, np.ndarray) or base_az.shape != shape:
        raise ValueError("Expected base_az[N,50,13] in degrees")
    if not isinstance(sector, np.ndarray) or sector.shape != (*shape, 37):
        raise ValueError("Expected sector[N,50,13,37] with ascending -90:5:90 centres")
    if any(arr.dtype.kind != "f" for arr in (views, base_az, sector)):
        raise ValueError("Predictions must be floating-point arrays")


def _fold(deg):
    x = (deg + 180.0) % 360.0 - 180.0
    return np.where(x < -90, -180 - x, np.where(x > 90, 180 - x, x))


def _blocks(views, base_az, sector):
    for lo in range(0, len(views), BATCH):
        sl = slice(lo, lo + BATCH)
        v = np.asarray(views[sl], dtype=np.float32)
        a = np.asarray(base_az[sl], dtype=np.float32)
        s = np.asarray(sector[sl], dtype=np.float32)
        if not (np.isfinite(v).all() and np.isfinite(a).all() and np.isfinite(s).all()):
            raise ValueError("Nonfinite inputs")
        if (np.min(v[..., :2]) < 0 or np.max(v[..., :2]) > 1 or np.min(v[..., 4]) < 0
                or np.min(s) < 0 or np.max(s) > 1):
            raise ValueError("Expected probabilities in [0,1] and nonnegative ranges")
        yield lo, v, _fold(a), s


def _candidates(v, s):
    # Keep evidence from any of the six views or any auxiliary direction.
    # The screen is fixed, independent of labels, and identical at inference.
    activity = (v[..., 0] + v[..., 1]) * 0.5
    return ((activity.max(axis=(1, 2)) >= ACTIVITY_FLOOR)
            | (s.max(axis=-1) >= SECTOR_FLOOR))


def _targets(truth, base_az):
    cells = np.asarray(truth.cells)
    angles = np.asarray(truth.angles)
    if (cells.ndim != 1 or cells.dtype.kind not in "iu" or cells.shape != angles.shape
            or not np.isfinite(angles).all() or (cells < 0).any() or (cells >= base_az.size).any()):
        raise ValueError("Invalid sparse frame/class labels")
    if hasattr(truth, "stop") and len(truth.stop) != len(base_az):
        raise ValueError("Mismatched prediction and annotation lengths")
    result = np.zeros(base_az.size, dtype=np.bool_)
    # Never let an unmatched second reference overwrite an earlier true hit.
    for lo in range(0, len(cells), 100_000):
        rows = cells[lo:lo + 100_000]
        estimate = _fold(base_az.flat[rows].astype(np.float64))
        true = _fold(angles[lo:lo + 100_000].astype(np.float64))
        result[rows[np.abs(estimate - true) <= 20.0]] = True
    return result


def _at(scores, degrees):
    """Linear interpolation; sector probabilities describe overlapping windows."""
    pos = np.clip((degrees + 90.0) / 5.0, 0.0, 36.0)
    lower = np.minimum(pos.astype(np.int32), 35)
    fraction = pos - lower.astype(np.float32)
    i = np.arange(len(pos))
    return scores[i, lower] * (1 - fraction) + scores[i, lower+1] * fraction


def _features(v, az, sector, cells):
    i, t, k = np.unravel_index(cells, az.shape)
    z = v[i, :, :, t, k, :]   # requested cells x gain x channel order x field
    centre = az[i, t, k]
    a, d = z[..., 0], z[..., 1]
    direction = _fold(np.degrees(np.arctan2(z[..., 3], z[..., 2])))
    distance = z[..., 4]
    norm = np.hypot(z[..., 2], z[..., 3])
    feat = []

    # Preserve the identity of the two prediction branches and of gain
    # changes. Channel order is summarized symmetrically after unmirroring.
    for probability in (a, d):
        levels = probability.mean(axis=2)
        gap = np.abs(probability[..., 0] - probability[..., 1])
        feat.extend((levels[:, 0], levels[:, 1], levels[:, 2],
                     levels[:, 2] - levels[:, 1], levels.std(axis=1),
                     probability.min(axis=(1, 2)), probability.max(axis=(1, 2)),
                     gap[:, 0], gap.mean(axis=1)))
    branch_gap = np.abs(a-d)
    feat.extend((branch_gap.mean(axis=(1,2)), branch_gap.max(axis=(1,2)),
                 norm.mean(axis=(1,2)), np.abs(norm - 1).mean(axis=(1,2)),
                 norm.std(axis=(1,2))))
    angular_gap = np.abs(direction - centre[:,None,None])
    opposite = np.abs(direction[..., 0] - direction[..., 1])
    confidence = a / (a.sum(axis=(1,2), keepdims=True) + 1e-8)
    feat.extend((np.abs(centre), angular_gap.mean(axis=(1,2)),
                 (confidence * angular_gap).sum(axis=(1,2)),
                 (confidence * (angular_gap <= 20)).sum(axis=(1,2)),
                 opposite[:, 0], opposite.mean(axis=1),
                 np.abs(direction[:,1] - direction[:,2]).mean(axis=1)))
    # Use the estimated distances only as model diagnostics; no distance
    # label is a predictor or part of the binary target.
    level = distance.mean(axis=(1,2))
    denom = level + 0.1
    feat.extend((level, distance.std(axis=(1,2)) / denom,
                 np.abs(distance[...,0]-distance[...,1]).mean(axis=1) / denom,
                 (distance[:,2]-distance[:,1]).mean(axis=1) / denom))

    # Compare the auxiliary head's field at the fixed angle, at its peak,
    # and outside the current angular tolerance. No azimuth is fitted here.
    s = sector[i,t,k]
    here = _at(s, centre)
    top = s.max(axis=1)
    offsets = np.abs(ANGLES[None] - centre[:,None])
    far = np.max(np.where(offsets > 20, s, 0.0), axis=1)
    feat.extend((here, top, s.mean(axis=1), top - here, here - far,
                 np.min(np.where(s == top[:, None], offsets, np.inf), axis=1),
                 (s * offsets).sum(axis=1) / (s.sum(axis=1) + 1e-8)))

    all_p = (v[..., 0] + v[..., 1]).mean(axis=(1,2)) * 0.5
    p0 = all_p[i,t,k]
    feat.extend((p0, all_p[i,t].sum(axis=1)-p0))
    for radius in (1, 4):
        past = np.maximum(t-radius, 0)
        future = np.minimum(t+radius, 49)
        p, q = all_p[i,past,k], all_p[i,future,k]
        left = np.abs(centre-az[i,past,k])
        right = np.abs(centre-az[i,future,k])
        feat.extend(((p+q)*0.5, np.abs(p-q), p0-(p+q)*0.5,
                     (p*left+q*right)/(p+q+1e-8),
                     np.abs(az[i,past,k] - az[i,future,k]),
                     0.5*(_at(sector[i,past,k], centre)
                          + _at(sector[i,future,k], centre))))
    return np.column_stack(feat).astype(np.float32, copy=False)


def _sample(views, base_az, sector, seed):
    # A uniform row sample keeps the conditional prevalence intact. Labels
    # never influence admission, so no inverse-prior offset is needed.
    pieces = [np.flatnonzero(_candidates(v,s)) + lo*650
              for lo,v,_,s in _blocks(views, base_az, sector)]
    ids = np.concatenate(pieces)
    total = len(ids)
    if total > MAX_ROWS:
        ids = np.sort(np.random.default_rng(seed).choice(ids, MAX_ROWS, replace=False))
    return ids, total


def fit(views, truth, base_az, sector, seed=202603):
    """Fit one shallow binary classifier jointly across categories and rooms."""
    _check(views, base_az, sector)
    if not len(views):
        raise ValueError("Empty training views")
    with threadpool_limits(limits=THREADS):
        ids, total = _sample(views, base_az, sector, seed)
        target = _targets(truth, base_az)[ids]
        model = dict(version=VERSION, seed=int(seed), candidates=total, rows=len(ids),
                     positives=int(target.sum()), classifier=None, features=0,
                     constant=float((target.sum()+0.5)/(len(target)+1)) if len(ids) else 0.0)
        if target.size == 0 or target.all() or not target.any():
            return model
        features = None
        for lo,v,az,s in _blocks(views, base_az, sector):
            start = int(np.searchsorted(ids, lo*650))
            end = int(np.searchsorted(ids, (lo+len(v))*650))
            if end <= start:
                continue
            part = _features(v, az, s, ids[start:end]-lo*650)
            if features is None:
                features = np.empty((len(ids), part.shape[1]), np.float32)
            features[start:end] = part
        clf = HistGradientBoostingClassifier(
            loss="log_loss", learning_rate=0.08, max_iter=64, max_leaf_nodes=15,
            max_depth=5, min_samples_leaf=max(16, min(160, len(ids)//500)),
            max_bins=96, l2_regularization=3.0, early_stopping=False, random_state=int(seed))
        clf.fit(features, target)
        model.update(classifier=clf, features=int(features.shape[1]))
    return model


def predict(model, views, base_az, sector):
    """Return [N,50,13] class-and-angle hit probabilities. Screened cells are zero."""
    _check(views, base_az, sector)
    if model.get("version") != VERSION:
        raise ValueError("Unknown confidence model")
    out = np.zeros(base_az.shape, dtype=np.float32)
    clf = model["classifier"]
    with threadpool_limits(limits=THREADS):
        for lo,v,az,s in _blocks(views, base_az, sector):
            ids = np.flatnonzero(_candidates(v,s))
            if not len(ids):
                continue
            if clf is None:
                pred = model["constant"]
            else:
                design = _features(v, az, s, ids)
                pred = clf.predict_proba(design)[:, 1]
            out[lo:lo + len(v)].flat[ids] = pred
    if not np.isfinite(out).all() or (out < 0).any() or (out > 1).any():
        raise FloatingPointError("Invalid predicted probabilities")
    return out
