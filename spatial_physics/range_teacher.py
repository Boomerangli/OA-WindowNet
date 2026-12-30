"""Independent acoustic distance teacher for the training rooms of stereo SELD.

Use the project root or its energy_adapt/ directory on PYTHONPATH. The input
directory contains feats_inner_val.npy, labels_inner_val.npy, and the matching
inner_train pair. fit() opens only those four arrays. Group IDs control sampling
and validation and are excluded from the predictors. Only fit on fold 3.

The report evaluates oracle active cells with one reference of a given class.
It does not measure detection, choose a ReCoOP blend, or estimate performance
on the final test recordings. Selection uses out-of-room predictions from the
training collection; those validation results are not an independent test.
"""

from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

try:  # The repository parent may be a namespace package.
    from energy_adapt import energy_adapt as base
except ImportError:
    import energy_adapt as base


VERSION = "full-fold3-acoustic-distance-v1"
SEED = 202512
MAX_ROWS = 200_000
THREADS = 3
STAGES = (48, 80)
BATCH = 48
SHARDS = ("inner_val", "inner_train")


def _physics(x):
    """Additional symmetric energy, spectral-shape and spatial statistics.

    C is the covariance eigenvalue contrast in the original seven-channel
    features. P*(1-C) is a bandwise energy proxy, not measured reverb power.
    Strong channel imbalance can also produce high C. This code does not
    assume an anechoic field or a known source level.
    """
    n = len(x)
    e = np.exp(np.clip(x[:, :2, :250], -100, 100) * np.float32(np.log(10) / 10))
    energy = e.mean(axis=1).reshape(n, 50, 5, 4, 16)
    intensity = x[:, 4, :250].reshape(energy.shape)
    msc = np.clip(x[:, 5, :250].reshape(energy.shape), 0, 1)
    eig = np.clip(x[:, 6, :250].reshape(energy.shape), 0, 1)
    mass = energy.sum(axis=(2, 4)) + np.float32(1e-10)

    def mean_power(z):
        return (energy * z).sum(axis=(2, 4)) / mass

    def dispersion(z):
        return np.sqrt(np.maximum(0, mean_power(z*z) - mean_power(z)**2))

    # Each band has five subframes of 20 ms and 16 Mel bins.
    low_contrast = base._db((energy * (1 - eig)).mean(axis=(2, 4)))
    uncorrelated = base._db((energy * (1 - msc)).mean(axis=(2, 4)))
    subframes = base._db(energy.mean(axis=-1))
    dynamics = subframes.std(axis=2)
    # Absolute frame levels alone also respond to the unknown source gain.
    # Shape cues are normalized per frame, without statistics from other clips.
    spectrum = energy.mean(axis=2).reshape(n, 50, 64)
    profile = spectrum / np.maximum(spectrum.sum(axis=2, keepdims=True), 1e-10)
    centroid = (profile * np.linspace(0, 1, 64, dtype=np.float32)).sum(axis=2)
    entropy = -(profile * np.log(np.maximum(profile, 1e-10))).sum(axis=2)
    flatness_db = base._db(spectrum).mean(axis=2) - base._db(spectrum.mean(axis=2))
    spectral = np.stack((centroid, entropy, flatness_db), axis=-1)
    return np.concatenate((low_contrast, uncorrelated, dynamics, dispersion(intensity),
                           dispersion(msc), dispersion(eig), spectral), axis=-1)


def _group_ids(splits):
    clips = [row for key in SHARDS for row in splits[key]]
    if not clips or any(row.get("fold") != 3 for row in clips):
        raise ValueError("Only explicit fold 3 records are accepted")
    if any(not key or not splits[key] for key in SHARDS):
        raise ValueError("Expected both training partitions")
    room_ids = [(str(c["site"]), str(c["room"])) for c in clips]
    mixed_ids = [(str(c["site"]), str(c["room"]), str(c["mix"])) for c in clips]
    names, room = base._labels(room_ids, len(clips), "room")
    _, mix = base._labels(mixed_ids, len(clips), "mix")
    if len(names) < 3:
        raise ValueError("A minimum of three distinct training rooms is required")
    offset = len(splits["inner_val"])
    old = np.zeros(len(clips), bool)
    old[:offset] = True
    old[offset::8] = True
    return names, room, mix, old


def _training(feat_dir, splits):
    """Stream each fixed-length slice from fresh read-only mappings.

    Reopening per 384 clips bounds resident mapped data. There is no
    concatenation of raw input tensors or of the dense label arrays.
    """
    root = Path(feat_dir)
    n = sum(len(splits[k]) for k in SHARDS)
    features = None
    ids, distances, overlaps = [], [], []
    base_dim = None
    offset = 0
    for split in SHARDS:
        size = len(splits[split])
        for start in range(0, size, 8 * BATCH):
            x = np.load(root / f"feats_{split}.npy", mmap_mode="r", allow_pickle=False)
            y = np.load(root / f"labels_{split}.npy", mmap_mode="r", allow_pickle=False)
            base._check_features(x)
            if len(x) != size or y.shape != (size, 50, 6, 4, 13) or y.dtype != np.float32:
                raise ValueError(f"Wrong feature or label layout for {split}")
            end = min(start + 8 * BATCH, size)
            for a in range(start, end, BATCH):
                b = min(a + BATCH, end)
                raw = x[a:b]
                old, cells, d, other = base._training_data(raw, y[a:b])
                extra = _physics(raw).reshape(len(raw) * 50, -1)
                if features is None:
                    base_dim = old.shape[1]
                    features = np.empty((n * 50, base_dim + extra.shape[1]), dtype=np.float32)
                sl = slice((offset + a) * 50, (offset + b) * 50)
                features[sl, :base_dim] = old
                features[sl, base_dim:] = extra
                ids.append(cells + (offset + a) * 650)
                distances.append(d)
                overlaps.append(other)
                del raw
            del x, y
        offset += size
    return (features, base_dim, np.concatenate(ids), np.concatenate(distances),
            np.concatenate(overlaps))


def _sample(rows, room, classes):
    """Reserve room-balanced quotas, redistributing unused capacity."""
    if len(rows) <= MAX_ROWS:
        return rows
    rng = np.random.default_rng(SEED)
    groups, counts = np.unique(room[rows], return_counts=True)
    budget = np.zeros_like(counts)
    left = MAX_ROWS
    for i, key in enumerate(np.argsort(counts, kind="stable")):
        budget[key] = min(int(counts[key]), left // (len(groups) - i))
        left -= int(budget[key])
    saved = []
    for r, q in zip(groups, budget):
        idx = rows[room[rows] == r]
        if len(idx) > q:
            label = classes[idx]
            freq = np.bincount(label, minlength=13)
            # Prefer rare classes, retaining at least one of each if possible.
            priority = rng.exponential(size=len(label)) * np.sqrt(freq[label])
            for c in np.flatnonzero(freq):
                subset = np.flatnonzero(label == c)
                priority[subset[priority[subset].argmin()]] = -1.0
            idx = idx[np.argpartition(priority, q - 1)[:q]]
        saved.append(idx)
    return np.concatenate(saved)


def _learn(features, ids, target, overlap, room, mix, rows, trees):
    idx = _sample(rows, room, ids % 13)
    if not len(idx):
        raise ValueError("No unambiguous distances in a training split")
    # Equalize room mass after reducing repeated mixture and overlap effects,
    # then weight absolute distance error by inverse true distance.
    weights = base._weights(room[idx], mix[idx], overlap[idx], target[idx])
    support = np.bincount(ids[idx] % 13, minlength=13)
    reg = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.075, max_iter=int(trees), max_leaf_nodes=20,
        max_depth=6, min_samples_leaf=min(192, max(16, len(idx) // 700)),
        max_bins=96, l2_regularization=3.0, categorical_features=[0],
        early_stopping=False, random_state=SEED)
    reg.fit(base._design(features, ids[idx]), target[idx], sample_weight=weights)
    # A full-training class-only reference uses identical rows and loss weights.
    median = np.zeros(13, np.float32)
    for k in np.flatnonzero(support):
        group = np.flatnonzero(ids[idx] % 13 == k)
        sorted_ids = group[np.argsort(target[idx[group]], kind="stable")]
        cdf = weights[sorted_ids].cumsum()
        median[k] = target[idx[sorted_ids[np.searchsorted(cdf, cdf[-1]/2)]]]
    return dict(version=VERSION, support=support, regressor=reg,
                constant_m=median, feature_count=features.shape[1], trees=int(trees))


def _scores(classes, y, estimates, mask):
    return {k:base._metric(classes[mask], y[mask], p[mask]) for k,p in estimates.items()}


def _averages(reports, keys):
    result = {}
    for key in keys:
        present = [r[key] for r in reports if r[key]["events"]]
        result[key] = {m:float(np.mean([r[m] for r in present])) if present else None
                       for m in ("macro_rde", "macro_mae_m")}
    return result


def fit(feat_dir, splits):
    """Fit the full training-fold teacher and return (joblib model, JSON report).

    Only inner_val and inner_train from manifest['splits'] are inspected. The
    original subset benchmark is retrained for each split after removing the
    held rooms. Thus the old subset description refers to the pool before
    splitting. It is not an evaluation of a pre-fitted model that saw the rooms.
    """
    names, clip_room, clip_mix, legacy = _group_ids(splits)
    with threadpool_limits(limits=THREADS):
        features, d0, ids, target, overlap = _training(feat_dir, splits)
        room, mix = clip_room[ids // 650], clip_mix[ids // 650]
        in_subset = legacy[ids // 650]
        classes = ids % 13
        teacher_names = {k:f"teacher_{k}" for k in STAGES}
        methods = ["class_median", "subset_energy", *teacher_names.values()]
        oof = {k:np.full(len(ids), np.nan, np.float32) for k in methods}
        folds = []
        # Assign whole rooms. No single room or its repeated mixtures can
        # contribute to both fit and validation inside any one fold.
        groups = GroupKFold(n_splits=3).split(clip_room, groups=clip_room)
        for tr, va in groups:
            held = np.unique(clip_room[va])
            if np.intersect1d(clip_room[tr], held).size:
                raise RuntimeError("Room leakage")
            train = np.flatnonzero(~np.isin(room, held))
            valid = np.flatnonzero(np.isin(room, held))
            if np.intersect1d(mix[train], mix[valid]).size:
                raise RuntimeError("Mixture leakage")
            full = _learn(features, ids, target, overlap, room, mix, train, max(STAGES))
            usable = valid[full["support"][classes[valid]] > 0]
            oof["class_median"][usable] = full["constant_m"][classes[usable]]
            for i in range(0, len(usable), 24576):
                idx = usable[i:i+24576]
                design = base._design(features, ids[idx])
                for step, prediction in enumerate(full["regressor"].staged_predict(design), 1):
                    if step in teacher_names:
                        oof[teacher_names[step]][idx] = np.maximum(0.01, prediction)
            sub = train[in_subset[train]]
            baseline_count = 0
            if len(sub):
                prior = base._fit_one(features[:, :d0], ids, target, overlap,
                                      room, mix, sub, SEED)
                baseline_count = int(prior["support"].sum())
                eligible = valid[prior["support"][classes[valid]] > 0]
                for i in range(0, len(eligible), 24576):
                    idx = eligible[i:i+24576]
                    oof["subset_energy"][idx] = base._estimates(
                        prior, features[:, :d0], ids[idx])
            folds.append(dict(held_rooms=[names[j] for j in held], train_clips=len(tr),
                              held_clips=len(va), subset_train_clips=int(legacy[tr].sum()),
                              fit_events=int(full["support"].sum()), subset_fit_events=baseline_count,
                              eligible_events=len(valid), supported_events=len(usable)))
        full_methods = {k:oof[k] for k in methods if k != "subset_energy"}
        all_full = np.logical_and.reduce([np.isfinite(v) for v in full_methods.values()])
        common = all_full & np.isfinite(oof["subset_energy"])
        if not all_full.any():
            raise ValueError("No examples have class support across training rooms")
        per_room, common_rows = [], []
        for j, name in enumerate(names):
            here = room == j
            own = _scores(classes, target, full_methods, here & all_full)
            matched = _scores(classes, target, oof, here & common)
            common_rows.append(matched)
            per_room.append(dict(room=name, eligible_events=int(here.sum()),
                                 available=own, common=matched))
        room_avg = _averages([r["available"] for r in per_room], full_methods)
        # A fixed weighting chosen before access to any held-out test data.
        # Normalize to the class-only reference; RDE has 4x the weight of MAE.
        ref = room_avg["class_median"]
        objective = {k:float(0.8 * room_avg[name]["macro_rde"] / max(ref["macro_rde"], 1e-6)
                             + 0.2 * room_avg[name]["macro_mae_m"] / max(ref["macro_mae_m"], 1e-6))
                     for k, name in teacher_names.items()}
        chosen = min(STAGES, key=lambda k:(objective[k], k))
        final = _learn(features, ids, target, overlap, room, mix,
                       np.arange(len(ids)), chosen)
        pooled = {name:_scores(classes, target, oof, use)
                  for name,use in (("all",common),("isolated",common & (overlap == 1)),
                                   ("overlap",common & (overlap > 1)))}
    report = dict(version=VERSION, sklearn=sklearn.__version__, seed=SEED,
                  protocol="three_grouped_splits_by_training_room",
                  n_clips=len(clip_room), subset_clips=int(legacy.sum()), n_rooms=len(names),
                  n_eligible=len(ids), n_common=int(common.sum()), n_full=int(all_full.sum()),
                  features=features.shape[1], max_events=MAX_ROWS,
                  train_events=int(final["support"].sum()), support=final["support"].tolist(),
                  selected_trees=chosen, selected_name=teacher_names[chosen],
                  objective_by_trees={str(k):v for k,v in objective.items()},
                  selection="0.8 * room-macro RDE / median RDE + 0.2 * room-macro MAE / median MAE",
                  folds=folds, rooms=per_room, equal_room_available=room_avg,
                  equal_room_common=_averages(common_rows, methods), pooled_common=pooled,
                  scope="Fold 3 only. Oracle single-source-per-class distances, other classes allowed. "
                        "Compare all four methods on common rows. No detection or blending here.")
    return final, report


def predict(model, x, active):
    """Return metre predictions and their validity mask without reading labels."""
    base._check_features(x)
    if (not isinstance(active, np.ndarray) or active.dtype != np.bool_
            or active.shape != (len(x), 50, 13)):
        raise ValueError("Expected boolean active[N,50,13]")
    if model.get("version") != VERSION or np.shape(model.get("support")) != (13,):
        raise ValueError("Wrong range teacher state")
    valid = active & (np.asarray(model["support"]) > 0)
    d = np.zeros(active.shape, dtype=np.float32)
    with threadpool_limits(limits=THREADS):
        for start in range(0, len(x), BATCH):
            sl = slice(start, start+BATCH)
            rows = np.flatnonzero(valid[sl])
            if len(rows):
                block = x[sl]
                f = np.concatenate((base._features(block), _physics(block)), axis=2)
                d[sl][valid[sl]] = base._estimates(model, f.reshape(-1, model["feature_count"]), rows)
    return d, valid
