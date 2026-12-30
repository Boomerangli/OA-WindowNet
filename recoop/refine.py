"""Training-side residual calibration of the *fixed* ReCoOP prediction pair.

Call fit_refiner with fold3 calibration views, their sparse Truth and the
fold3-only calibrate.fit result. The module has no dataset or file reader.
In each of three grouped splits the original calibrator is fitted anew,
excluding all clips of the held-in validation mixtures. Only active predictions
paired to exactly one same-class reference are training observations. These
include localization misses: filtering by spatial correctness would truncate
the residual distribution. Other classes may be active in the same frame.

Two small, shared histograms of regression trees predict corrections to the
calibrated distance and angle. For s=max(d_est,0.5 m), fitting a normalized
residual (d_true-d_est)/s by absolute error weighted by s/d_true minimizes
relative error. Each task also uses tempered inverse class frequency. Azimuth
uses a reflected coordinate system and absolute error in degrees. No time,
room or recording identity from the dataset is supplied to the regressors.

Out-of-fold predictions select one of nine fixed shrinkage pairs, including
identity. Scores are rounded and matched by recmetrics. No increase in either
macro localization error or loss of macro F20 is accepted in this internal
comparison. Retrain on the whole calibration collection after selection.
The published networks may already have seen all fold3 rooms. This diagnostic
does not establish performance on unrelated recordings or guarantee an RDE.

Persist the returned dict with joblib.dump. Load only one's own trusted
artifacts in a matching sklearn environment. The diagnostics key is JSON-ready.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import calibrate
from recmetrics import Truth, score_arrays


VERSION = "recoop-refiner-v1"
MIXES = (0.0, 0.5, 1.0)
CHUNK = 128
MAX_ROWS = 250_000
SEED = 202503


def _key(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _check(views):
    if views.ndim != 5 or views.shape[1:] != (2, 50, 13, 5) or views.dtype.kind != "f":
        raise ValueError("Expected floating-point [clips,2,50,13,5] mirrored ReCoOP views")


def _subset(truth, clips):
    """Subset sorted clip positions, preserving within-cell order for ties."""
    loc = np.full(len(truth.cluster), -1, np.int64)
    loc[clips] = np.arange(len(clips))
    mapped = loc[truth.cells // 650]
    keep = mapped >= 0
    ids, group = np.unique(truth.cluster[clips], return_inverse=True)
    cells = mapped[keep] * 650 + truth.cells[keep] % 650
    return Truth(truth.keys[ids], group, truth.stop[clips], cells,
                 truth.angles[keep], truth.cm[keep], truth.compat[keep])


def _window_sum(array, radius):
    """Truncated moving sums, no influence across clip boundaries."""
    integral = np.pad(array.cumsum(axis=1, dtype=np.float64), ((0, 0), (1, 0), (0, 0)))
    t = np.arange(50)
    return integral[:, np.minimum(t + radius + 1, 50)] - integral[:, np.maximum(t - radius, 0)]


def _features(views, az, distance, selection):
    """Compute features for selected cells only, in row-major order."""
    loc = np.nonzero(selection)
    _, frame, category = loc
    direct, reflected = views[:, 0], views[:, 1]
    da, db = direct[loc], reflected[loc]
    sign = np.where(az[loc] < 0, -1.0, 1.0).astype(np.float32)
    scale = np.maximum(distance[loc], 0.5)
    # Canonicalize the pair so a source on the left and its reflected
    # counterpart expose the same features, including network asymmetries.
    left = np.where(sign[:, None] > 0, da, db)
    right = np.where(sign[:, None] > 0, db, da)
    columns = [category, np.minimum(frame, 49 - frame), np.abs(az[loc]), distance[loc]]
    for branch in (left, right):
        columns.extend((branch[:, 0], branch[:, 1], branch[:, 2],
                        branch[:, 3] * sign, branch[:, 4],
                        np.hypot(branch[:, 2], branch[:, 3])))
    columns.extend((np.abs(da[:, 0] - db[:, 0]), np.abs(da[:, 1] - db[:, 1]),
                    (left[:, 4] - right[:, 4]) / scale,
                    np.abs(calibrate.angle(da) - calibrate.angle(db))))

    doa_prob = (direct[..., 0] + reflected[..., 0]) * 0.5
    sde_prob = (direct[..., 1] + reflected[..., 1]) * 0.5
    all_prob = (doa_prob + sde_prob) * 0.5
    # Context uses predictions only. The true source count is not an input.
    other_mass = all_prob.sum(axis=2)[loc[:2]] - all_prob[loc]
    columns.extend((other_mass, (all_prob > 0.5).sum(axis=2)[loc[:2]] - (all_prob[loc] > 0.5),
                    all_prob.mean(axis=1)[loc[0], category]))
    for values, confidence, gain in ((distance, sde_prob, 1.0 / scale), (az, doa_prob, sign)):
        weight = confidence ** 2
        for radius in (3, 12):
            total = _window_sum(weight, radius)[loc]
            den = np.maximum(total, 1e-8)
            mean = _window_sum(values * weight, radius)[loc] / den
            second = _window_sum(values ** 2 * weight, radius)[loc] / den
            spread = np.sqrt(np.maximum(0, second - mean ** 2))
            columns.extend((total, (mean - values[loc]) * gain, spread * np.abs(gain)))
    return np.column_stack(columns).astype(np.float32), scale, sign


def _training_rows(views, truth, cfg):
    active, az, dist = calibrate.decode(views, "Calibrated", cfg)
    gt_a, gt_d, count = calibrate.dense(truth)
    selection = active & (count == 1) & (gt_d > 0)
    hits = np.flatnonzero(selection)
    if len(hits) > MAX_ROWS:
        keep = np.random.default_rng(SEED).choice(hits, MAX_ROWS, replace=False)
        selection.fill(False)
        selection.flat[keep] = True
    features, scales, signs = [], [], []
    for lo in range(0, len(views), CHUNK):
        sl = slice(lo, lo + CHUNK)
        if selection[sl].any():
            x, s, sign = _features(views[sl], az[sl], dist[sl], selection[sl])
            features.append(x)
            scales.append(s)
            signs.append(sign)
    if not features:
        return None
    x = np.concatenate(features)
    scale, sign = np.concatenate(scales), np.concatenate(signs)
    classes = x[:, 0].astype(int)
    support = np.bincount(classes, minlength=13)
    # Pool classes; temper extreme weights in a sparse class.
    prior = np.clip(np.sqrt(len(x) / (13 * support[classes])), 0.25, 4)
    y = gt_d[selection].astype(np.float64)
    response = ((y - dist[selection]) / scale, (gt_a[selection] - az[selection]) * sign)
    weights = (prior * scale / y, prior)
    return x, response, weights, support


def _learn(views, truth, cfg):
    rows = _training_rows(views, truth, cfg)
    if rows is None:
        return (None, None), np.zeros(13, dtype=int)
    x, response, weights, support = rows
    trees = []
    for target, weight in zip(response, weights):
        # Deliberately shallow. No row-wise early-stopping split: neighbouring
        # time frames of the same original mixture must not select the model.
        reg = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.08, max_iter=56, max_leaf_nodes=12,
            max_depth=5, min_samples_leaf=max(32, min(256, len(x) // 200)),
            l2_regularization=2.0, max_bins=96, categorical_features=[0],
            early_stopping=False, random_state=SEED)
        reg.fit(x, target, sample_weight=weight / weight.mean())
        trees.append(reg)
    return tuple(trees), support


def _corrections(views, cfg, models, support):
    """Return the unmodified decisions and bounded increments for both tasks."""
    shape = (len(views), 50, 13)
    active = np.empty(shape, dtype=bool)
    az, meters = (np.empty(shape, dtype=np.float32) for _ in range(2))
    da, dd = (np.zeros(shape, dtype=np.float32) for _ in range(2))
    for lo in range(0, len(views), CHUNK):
        sl = slice(lo, lo + CHUNK)
        v = views[sl]
        act, a, d = calibrate.decode(v, "Calibrated", cfg)
        active[sl], az[sl], meters[sl] = act, a, d
        use = act & (np.asarray(support)[None, None, :] > 0)
        if not use.any() or models[0] is None:
            continue
        x, scale, sign = _features(v, a, d, use)
        # Impose fixed limits on individual corrections, particularly for
        # false positives and off-distribution estimates.
        dd[sl][use] = np.clip(models[0].predict(x), -0.5, 0.5) * scale
        da[sl][use] = np.clip(models[1].predict(x), -20.0, 20.0) * sign
    return active, az, meters, da, dd


def _mix(parts, angle_weight, distance_weight):
    active, az, meters, da, dd = parts
    return active, np.clip(az + angle_weight * da, -90, 90), np.maximum(0, meters + distance_weight * dd)


def _summary(stats):
    tp, fp, bad, fn, matched, angle, cm, rel = stats.sum(axis=0)
    valid = matched > 0
    f20 = np.mean(tp / np.maximum(1e-12, tp + bad + 0.5 * (fp + fn)))
    def macro(values):
        return float(np.mean(values[valid] / matched[valid])) if valid.any() else None
    return dict(f20_pct=float(100 * f20), doae_deg=macro(angle),
                rde_ratio=macro(rel), mae_m=macro(cm / 100), valid_classes=int(valid.sum()))


def _select(truth, parts):
    results = []
    for aw in MIXES:
        for dw in MIXES:
            _, stats = score_arrays(truth, *_mix(parts, aw, dw))
            results.append(dict(angle_weight=aw, distance_weight=dw, **_summary(stats)))
    base = results[0]
    chosen, best_gain = base, 0.0
    if base["valid_classes"]:
        for r in results[1:]:
            if (r["f20_pct"] < base["f20_pct"] or r["doae_deg"] > base["doae_deg"]
                    or r["rde_ratio"] > base["rde_ratio"]):
                continue
            gain = ((base["rde_ratio"] - r["rde_ratio"]) / max(0.001, base["rde_ratio"])
                    + (base["doae_deg"] - r["doae_deg"]) / max(1.0, base["doae_deg"]))
            # Deterministic tie break: the simpler (smaller) correction wins.
            if gain > best_gain:
                chosen, best_gain = r, gain
    return chosen, results


def fit_refiner(views, truth, cfg):
    """Fit on fold3 only. Caller is responsible for verifying its manifest."""
    _check(views)
    n = len(views)
    if n != len(truth.cluster) or cfg.get("fold3_clips") != n:
        raise ValueError("Calibration views, truth and fold3 configuration do not align")
    if len(np.unique(truth.cluster)) < 3:
        raise ValueError("Three distinct recording clusters are required")
    shape = (n, 50, 13)
    oof = [np.empty(shape, dtype=bool)] + [np.empty(shape, np.float32) for _ in range(4)]
    folds = []
    with threadpool_limits(limits=8):
        for train, valid in GroupKFold(n_splits=3).split(views, groups=truth.cluster):
            if np.intersect1d(truth.cluster[train], truth.cluster[valid]).size:
                raise RuntimeError("A recording entered both sides of a split")
            tr = _subset(truth, train)
            if not len(tr.cells):
                raise ValueError("Empty training labels in a calibration split")
            vv = views[train]
            inner_cfg = calibrate.fit(vv, tr)
            models, support = _learn(vv, tr, inner_cfg)
            del vv
            for dst, values in zip(oof, _corrections(views[valid], inner_cfg, models, support)):
                dst[valid] = values
            folds.append(dict(train_clips=len(train), valid_clips=len(valid),
                              fit_rows=int(support.sum()),
                              valid_clusters=truth.keys[np.unique(truth.cluster[valid])].tolist()))
        chosen, results = _select(truth, oof)
        del oof
        final_models, support = _learn(views, truth, cfg)
    return dict(version=VERSION, cfg_sha256=_key(cfg), models=final_models,
                support=support.tolist(), angle_weight=chosen["angle_weight"],
                distance_weight=chosen["distance_weight"],
                diagnostics=dict(folds=folds, candidates=results, selected=chosen,
                                 sklearn=sklearn.__version__, fold3_clips=n, rows=int(support.sum())))


def refine(views, cfg, params):
    """Return (active, folded angle, metres). Predictions alone enter this path."""
    _check(views)
    if params.get("version") != VERSION or params.get("cfg_sha256") != _key(cfg):
        raise ValueError("Mismatched ReCoOP calibration and residual model")
    if params["angle_weight"] == params["distance_weight"] == 0.0:
        return calibrate.decode(views, "Calibrated", cfg)
    with threadpool_limits(limits=8):
        parts = _corrections(views, cfg, params["models"], params["support"])
    return _mix(parts, params["angle_weight"], params["distance_weight"])
