"""Independent acoustic range estimator for stereo ReCoOP experiments.

Use training-fold arrays only. fit(x, y, rooms, mixes, seed=202512) returns
(model, report). The fitted model is joblib-compatible. The report contains
leave-one-room-out estimates, not performance on a held-out test dataset.
predict(model, x, active) returns float32 metres and a boolean validity mask.

This is an independent use of energy cues inspired by the GMHN idea. It
does not reproduce GMHN, use BEATs, consume ReCoOP scores, or train an
activity detector. The caller supplies a binary mask only to request rows.
Room and mix identifiers are confined to splitting, sampling and weighting.
There are no file readers, dataset paths, training checkpoints or tuned
fusion strengths here. The caller must keep the evaluation fold separate.
"""

from __future__ import annotations

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


VERSION = "stereo-energy-range-v1"
BATCH = 48
MAX_TRAIN = 60000
TREES = 40
LIMIT = 3
EPS = np.float32(1e-10)


def _check_features(x):
    if not isinstance(x, np.ndarray) or x.ndim != 4 or x.shape[1:] != (7, 251, 64):
        raise ValueError("Expected unstandardized [N,7,251,64] L,R,M,S,I,MSC,C")
    if x.dtype != np.float32:
        raise ValueError("Expected float32 unstandardized input")


def _db(p):
    return np.float32(10) * np.log10(np.maximum(p, EPS))


def _context(energy):
    """Frame energy (dB) minus mean dB in up to five preceding/following frames."""
    before = np.pad(energy.cumsum(axis=1, dtype=np.float64), ((0, 0), (1, 0), (0, 0)))
    t = np.arange(50)
    # No centre frame in the comparison window and no cross-clip padding.
    for start, stop in ((np.maximum(0, t-5), t), (t+1, np.minimum(t+6, 50))):
        n = (stop - start)[None, :, None]
        avg = (before[:, stop, :] - before[:, start, :]) / np.maximum(1, n)
        yield np.where(n > 0, energy - avg, 0).astype(np.float32)


def _features(x):
    """One feature vector per audio frame, independent of labels and room IDs.

    Map output frame t to Mel frames 5t,...,5t+4. The last 20 ms grid point
    is the right boundary at 5.00 s. Pool squared magnitudes in linear units.
    """
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    n = len(x)
    db = x[:, :4, :250].reshape(n, 4, 50, 5, 64)
    power = np.exp(np.clip(db, -100, 100) * np.float32(np.log(10) / 10))
    frame = power.mean(axis=3)
    left, right, mid, side = (frame[:, j] for j in range(4))
    pooled = (left + right) * 0.5
    broad = _db(frame.mean(axis=-1)).transpose(0, 2, 1)
    # Channel sorting makes distance invariant to reversing the two microphones.
    symmetric_lr = np.sort(broad[:, :, :2], axis=-1)
    ms = broad[:, :, 2:]
    level = _db(pooled.mean(axis=2, keepdims=True))
    short = _db(power[:, :2].mean(axis=(1, 4)))
    parts = [symmetric_lr, ms, level, np.diff(symmetric_lr, axis=-1),
             ms[:, :, :1] - ms[:, :, 1:],
             short.max(axis=-1, keepdims=True) - level,
             short.min(axis=-1, keepdims=True) - level]
    # Four contiguous groups of 16 Mel bands. The frequency maxima and medians
    # are computed after the 100 ms temporal pool, not across the whole clip.
    def bands(v):
        return v.reshape(n, 50, 4, 16)

    def band_mean(v):
        return bands(v).mean(axis=-1)

    sub = bands(pooled)
    levels = _db(sub.mean(axis=-1))
    m, s = band_mean(mid), band_mean(side)
    l, r = band_mean(left), band_mean(right)
    parts.extend([levels, _db(sub.max(axis=-1)), _db(np.median(sub, axis=-1)),
                  levels - level, np.abs(l - r) / (l + r + EPS),
                  (m - s) / (m + s + EPS), _db(m) - _db(s)])

    # Signed intensity changes sign on reflection. Apply abs only after
    # integrating the signed values so cancellation still carries information.
    weights = (power[:, 0] + power[:, 1]).reshape(n, 50, 5, 4, 16)
    total = weights.sum(axis=(2, 4)) + EPS
    for channel in range(4, 7):
        cue = x[:, channel, :250].reshape(n, 50, 5, 4, 16)
        average = (weights * cue).sum(axis=(2, 4)) / total
        parts.append(np.abs(average) if channel == 4 else average)
    # Keep absolute energy, then contrast it with local level and clip floor.
    group = np.concatenate((level, ms, levels), axis=2)
    parts.extend(_context(group))
    parts.append(level - np.percentile(level, 10, axis=1, keepdims=True).astype(np.float32))
    return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)


def _training_data(x, y):
    # Store one compact feature row per frame. Never expand all 13 classes.
    compact = None
    ids, targets, concurrency = [], [], []
    for start in range(0, len(x), BATCH):
        sl = slice(start, start + BATCH)
        f = _features(x[sl])
        if compact is None:
            compact = np.empty((len(x), 50, f.shape[-1]), np.float32)
        compact[sl] = f
        block = y[sl]
        mask = block[:, :, :, 0, :]
        metres = block[:, :, :, 3, :]
        if not np.all((mask == 0) | (mask == 1)):
            raise ValueError("Activity plane must be binary")
        enabled = mask == 1
        if not np.isfinite(metres[enabled]).all() or np.any(metres[enabled] < 0):
            raise ValueError("Invalid active distance label")
        counts = enabled.sum(axis=2)
        distance = np.where(enabled, metres, 0.0).sum(axis=2)
        selected = (counts == 1) & (distance > 0)
        # Other classes can overlap. Never use their true activity as input.
        at = np.flatnonzero(selected)
        ids.append(at + start * 650)
        targets.append(distance[selected].astype(np.float64))
        concurrency.append(counts.sum(axis=2).ravel()[at // 13])
    return compact.reshape(len(x) * 50, -1), np.concatenate(ids), np.concatenate(targets), np.concatenate(concurrency)


def _labels(values, n, what):
    a = np.asarray(values)
    if a.ndim not in (1, 2) or len(a) != n or a.size == 0:
        raise ValueError(f"Expected one {what} identifier per clip")
    a = a.astype(str).reshape(n, -1)
    if np.isin(a, ["", "nan", "None"]).any():
        raise ValueError(f"Missing {what} identifier")
    distinct, inverse = np.unique(a, axis=0, return_inverse=True)
    return [" / ".join(row) for row in distinct], inverse.ravel()


def _design(features, ids):
    # The only non-acoustic column is the requested class, categorical.
    result = np.empty((len(ids), features.shape[1] + 1), np.float32)
    result[:, 0] = ids % 13
    result[:, 1:] = features[ids // 13]
    return result


def _sample(train, rooms, classes, seed):
    """Equal room budgets. Preserve rare classes, then temper class imbalance."""
    if len(train) <= MAX_TRAIN:
        return train
    groups = np.unique(rooms[train])
    limit = MAX_TRAIN // len(groups)
    rng = np.random.default_rng(seed)
    chunks = []
    for room in groups:
        pool = train[rooms[train] == room]
        if len(pool) <= limit:
            chunks.append(pool)
            continue
        categories = classes[pool]
        n = np.bincount(categories, minlength=13)
        # Priority sampling without replacement. One guaranteed row per
        # observed class prevents a very sparse class disappearing by chance.
        priority = rng.exponential(size=len(pool)) * np.sqrt(n[categories])
        for k in np.flatnonzero(n):
            where = np.flatnonzero(categories == k)
            priority[where[priority[where].argmin()]] = -1
        chunks.append(pool[np.argpartition(priority, limit - 1)[:limit]])
    return np.concatenate(chunks)


def _weights(room, mix, count, distance):
    # Downweight correlated events from long mixtures and dense overlaps.
    # Normalize within room BEFORE weighting by 1/d for the RDE loss.
    mass = 1.0 / np.sqrt(np.bincount(mix)[mix] * count.astype(np.float64))
    mass /= np.bincount(room, weights=mass)[room]
    weights = mass / distance
    return weights / weights.mean()


def _fit_one(features, ids, metres, concurrency, rooms, mixes, train, seed):
    chosen = _sample(train, rooms, ids % 13, seed)
    if not len(chosen):
        raise ValueError("No unambiguous training distances in a room split")
    obs = ids[chosen]
    y = metres[chosen]
    w = _weights(rooms[chosen], mixes[chosen], concurrency[chosen], y)
    support = np.bincount(obs % 13, minlength=13)
    # Conditional constant with the identical weighted absolute-error loss.
    constant = np.zeros(13, np.float32)
    for k in np.flatnonzero(support):
        rows = np.flatnonzero(obs % 13 == k)
        rows = rows[np.argsort(y[rows], kind="stable")]
        cw = w[rows].cumsum()
        constant[k] = y[rows[np.searchsorted(cw, cw[-1] * 0.5)]]
    reg = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.10, max_iter=TREES, max_leaf_nodes=12,
        max_depth=5, min_samples_leaf=min(120, max(16, len(y) // 450)),
        max_bins=64, l2_regularization=1.0, categorical_features=[0],
        early_stopping=False, random_state=seed)
    reg.fit(_design(features, obs), y, sample_weight=w)
    return dict(version=VERSION, regressor=reg, support=support,
                constant_m=constant, feature_count=features.shape[1], seed=int(seed))


def _metric(group, y, pred):
    if not len(y):
        return dict(events=0, classes=0, macro_rde=None, macro_mae_m=None)
    n = np.bincount(group, minlength=13)
    keep = n > 0
    def macro(a):
        return float((np.bincount(group, weights=a, minlength=13)[keep] / n[keep]).mean())
    err = np.abs(y - pred)
    return dict(events=len(y), classes=int(keep.sum()), macro_rde=macro(err / y),
                macro_mae_m=macro(err), pooled_rde=float(np.mean(err / y)))


def _estimates(model, features, ids):
    if not len(ids):
        return np.empty(0, np.float32)
    d = model["regressor"].predict(_design(features, ids))
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite estimate")
    return np.maximum(0.01, d).astype(np.float32)


def fit(x, y, rooms, mixes, seed=202512):
    """Fit on training recordings only, leaving each specified room out in turn.

    x is float32 [N,7,251,64] in raw feature order (dB L/R/M/S, I, MSC, C).
    y is ADPIT [N,50,6,4,13], activity at plane 0 and distance in metres at 3.
    rooms and mixes are one label or tuple per recording. Supply globally
    unique room IDs, e.g. site+room. Reused mix numbers are scoped to rooms.
    No room name or mix number is saved in the returned estimator.
    """
    _check_features(x)
    if not isinstance(y, np.ndarray) or y.shape != (len(x), 50, 6, 4, 13) or y.dtype.kind != "f":
        raise ValueError("Expected floating-point [N,50,6,4,13] ADPIT labels")
    names, clip_room = _labels(rooms, len(x), "room")
    _, mix_number = _labels(mixes, len(x), "mix")
    if len(names) < 2:
        raise ValueError("At least two distinct training rooms are required")
    _, clip_mix = np.unique(np.column_stack((clip_room, mix_number)), axis=0, return_inverse=True)
    with threadpool_limits(limits=LIMIT):
        features, ids, gt, overlap = _training_data(x, y)
        room = clip_room[ids // 650]
        mix = clip_mix.ravel()[ids // 650]
        category = ids % 13
        oof = np.full(len(ids), np.nan, np.float32)
        reference = np.full_like(oof, np.nan)
        folds = []
        for j, name in enumerate(names):
            train, valid = np.flatnonzero(room != j), np.flatnonzero(room == j)
            if np.intersect1d(mix[train], mix[valid]).size:
                raise RuntimeError("Recording group overlap in a held-room split")
            model = _fit_one(features, ids, gt, overlap, room, mix, train, int(seed))
            take = valid[model["support"][category[valid]] > 0]
            reference[take] = model["constant_m"][category[take]]
            for start in range(0, len(take), 32768):
                ii = take[start:start+32768]
                oof[ii] = _estimates(model, features, ids[ii])
            folds.append(dict(room=name, held_clips=int((clip_room == j).sum()),
                              held_mixes=int(np.unique(clip_mix.ravel()[clip_room == j]).size),
                              train_events=int(model["support"].sum()), eligible_events=len(valid),
                              unsupported_events=len(valid) - len(take),
                              class_median=_metric(category[take], gt[take], reference[take]),
                              energy=_metric(category[take], gt[take], oof[take])))
        supported = np.isfinite(oof)
        pooled = {}
        for kind, use in (("all", supported), ("isolated", supported & (overlap == 1)),
                          ("overlap", supported & (overlap > 1))):
            pooled[kind] = {k:_metric(category[use], gt[use], p[use])
                            for k, p in (("energy", oof), ("class_median", reference))}
        by_room = {}
        for key in ("energy", "class_median"):
            valid = [f[key] for f in folds if f[key]["events"]]
            by_room[key] = {metric:float(np.mean([v[metric] for v in valid])) if valid else None
                            for metric in ("macro_rde", "macro_mae_m")}
        final = _fit_one(features, ids, gt, overlap, room, mix, np.arange(len(ids)), int(seed))
    report = dict(version=VERSION, validation="leave_one_training_room_out",
                  sklearn=sklearn.__version__, seed=int(seed), n_clips=len(x), n_rooms=len(names),
                  frame_features=features.shape[1], fit_events=int(final["support"].sum()),
                  support=final["support"].tolist(), max_train=MAX_TRAIN, trees=TREES,
                  folds=folds, equal_room_mean=by_room, pooled=pooled,
                  scope="Oracle active, positive distance and one source of that class. "
                        "Other classes may overlap. No evaluation split, decoder or fusion selection.")
    return final, report


def predict(model, x, active):
    """Estimate distances for supported active cells, zero and False elsewhere."""
    _check_features(x)
    if (not isinstance(active, np.ndarray) or active.dtype != np.bool_
            or active.shape != (len(x), 50, 13)):
        raise ValueError("active must be a boolean array [N,50,13]")
    if model.get("version") != VERSION or np.shape(model.get("support")) != (13,):
        raise ValueError("Wrong energy estimator")
    valid = active & (np.asarray(model["support"]) > 0)
    metres = np.zeros(valid.shape, np.float32)
    with threadpool_limits(limits=LIMIT):
        for start in range(0, len(x), BATCH):
            sl = slice(start, start+BATCH)
            rows = np.flatnonzero(valid[sl])
            if len(rows):
                frames = _features(x[sl]).reshape(-1, model["feature_count"])
                metres[sl][valid[sl]] = _estimates(model, frames, rows)
    return metres, valid
