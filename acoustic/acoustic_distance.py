"""Fold3-only diagnostic of independent acoustic range estimation for ReCoOP.

No evaluation-fold array, WAV, CSV or model file is opened. The only labels
are the two fold3 ADPIT training caches. Models are discarded after prediction.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from calibrate import aggregate, temporal


MANIFEST = 'bcaac1f948d8d38b7ac22100f8da18b57c4f380acfdc3828c0f59f114334f3bf'
TRAIN_ONLY = (('inner_val', 1), ('inner_train', 8))
N = 5051
ROOMS = 9
FRACTION = 0.15
SEED = 202503
FEATURES = ('msc', 'eig', 'abs_i', 'msc_sd', 'modulation', 'attack', 'decay', 'tail_drop')
METHODS = ('temporal', 'acoustic', 'blend')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _map(path, shape, dtype):
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    require(data.shape == shape and data.dtype == dtype, f'Bad cache shape or type: {path}')
    return data


def _raw(root, name, n, targets=False):
    require(name in dict(TRAIN_ONLY), 'Only cached fold3 rows are permitted')
    prefixes = ('labels', 'y') if targets else ('feats', 'X')
    paths = [root / f'{p}_{name}.npy' for p in prefixes]
    found = [path for path in paths if path.is_file()]
    require(len(found) == 1, f'Expected one {prefixes} cache for {name}')
    if targets:
        return _map(found[0], (n, 50, 6, 4, 13), np.float32)
    data = np.load(found[0], mmap_mode='r', allow_pickle=False)
    require(data.shape == (n, 7, 251, 64) and data.dtype in (np.float32, np.float16),
            'Expected raw seven-channel cache')
    return data


def _windows(raw):
    """Four bands per 100 ms frame. No absolute level, class or room ID."""
    require(raw.shape[1:] == (7, 251, 64) and np.isfinite(raw).all(), 'Bad physical features')
    x = raw[:, :, :250].astype(np.float32, copy=False)
    # Relative linear power over the clip. Clipping protects tiny denominators.
    db = x[:, :2]
    relative = db - db.max(axis=(1, 2, 3), keepdims=True)
    power = np.power(10., np.maximum(relative, -100.) * 0.1).sum(axis=1)
    shape = (len(raw), 50, 5, 4, 16)
    power = power.reshape(shape)
    block = power.sum(axis=-1)
    weight = power / block[..., None]
    def band(channel, absolute=False):
        values = x[:, channel].reshape(shape)
        return (weight * (np.abs(values) if absolute else values)).sum(axis=-1)
    msc = band(5)
    eig = band(6)
    imbalance = band(4, absolute=True)
    energy = 10 * np.log10(block)
    peak = energy.max(axis=2)
    # Only the five 20 ms hops of the current frame. The last STFT centre
    # is at the clip end, so it does not start an additional target frame.
    vals = [msc.mean(2), eig.mean(2), imbalance.mean(2), msc.std(2), energy.std(2),
            peak - energy[:, :, 0], peak - energy[:, :, -1],
            np.maximum(0., energy[:, :, :2].mean(2) - energy[:, :, -2:].mean(2))]
    return np.concatenate(vals, axis=-1).astype(np.float32)


def _collect(feat_dir, views_dir):
    path = feat_dir / 'split_manifest.json'
    require(digest(path) == MANIFEST, 'Split manifest does not match the reference run')
    splits = json.loads(path.read_bytes())['splits']
    spec = [(name, np.arange(0, len(splits[name]), step)) for name, step in TRAIN_ONLY]
    selected = [splits[name][i] for name, ix in spec for i in ix]
    require(len(selected) == N and all(c['fold'] == 3 for c in selected), 'Expected only fold3')
    require(len({c['wav'] for c in selected}) == N, 'Duplicate calibration recordings')
    meta = feat_dir / 'cache_meta.json'
    if meta.exists():
        info = json.loads(meta.read_bytes())
        require(info['manifest_sha256'] == MANIFEST and info['channel_names'] ==
                ['L_mel', 'R_mel', 'M_mel', 'S_mel', 'I_MS', 'MSC_LR', 'EIG_COH'],
                'Unexpected raw feature layout or split')
    identity = views_dir / 'view_identity.json'
    if identity.exists():
        require(json.loads(identity.read_bytes())['manifest'] == MANIFEST, 'Incompatible ReCoOP cache')
    flags = _map(views_dir / 'cal_done.npy', (N,), np.uint8)
    require((flags == 1).all(), 'Incomplete fold3 predictions')
    views = _map(views_dir / 'cal_views.npy', (N, 2, 50, 13, 5), np.float32)
    room_names, room_ids = np.unique([f"{c['site']}_room{c['room']}" for c in selected], return_inverse=True)
    mix_names, mixture = np.unique([c['cluster_id'] for c in selected], return_inverse=True)
    require(len(room_names) == ROOMS, 'Unexpected number of calibration rooms')
    require(all(len(np.unique(room_ids[mixture == i])) == 1 for i in range(len(mix_names))),
            'Mixture IDs cross room boundaries')
    pieces = []
    position = 0
    for name, ix in spec:
        raw = _raw(feat_dir, name, len(splits[name]))
        targets = _raw(feat_dir, name, len(splits[name]), targets=True)
        for start in range(0, len(ix), 32):
            ii = ix[start:start+32]
            maps = _windows(raw[ii])
            y = targets[ii]
            v = views[position:position + len(ii)]
            require(np.isfinite(v).all() and np.isfinite(y).all(), 'Nonfinite values')
            require((v[..., 4] >= 0).all() and ((v[..., :2] >= 0) & (v[..., :2] <= 1)).all(),
                    'Invalid ReCoOP range or probability')
            # Each nonempty ADPIT track slot denotes one distinct reference.
            present = y[:, :, :, 0, :] > 0.5
            solo = present.sum(axis=(2, 3)) == 1
            i, t, track, cls = np.nonzero(present & solo[:, :, None, None])
            gt = y[i, t, track, 3, cls]
            require((gt > 0).all(), 'Nonpositive reference range')
            pred = temporal(aggregate(v))
            active = pred[..., 0] + pred[..., 1] > 1
            matched = active[i, t, cls]
            single = active.sum(axis=2)[i, t] == 1
            pieces.append((maps[i, t], gt.astype(float), cls, room_ids[position+i],
                           mixture[position+i], pred[i, t, cls, 4].astype(float), matched, single))
            position += len(ii)
        del raw, targets
        print('Extracted', position, 'training clips', flush=True)
    require(position == N, 'Wrong number of positions')
    return room_names, tuple(np.concatenate(x) for x in zip(*pieces))


def _weights(y, rooms, mixes):
    """Equal total mass per room and per mix within a room, before loss weighting."""
    _, ix, counts = np.unique(mixes, return_inverse=True, return_counts=True)
    w = 1 / counts[ix].astype(float)
    w /= np.bincount(rooms, weights=w)[rooms]
    order = np.argsort(y)
    scale = y[order[np.searchsorted(np.cumsum(w[order]), w.sum()/2)]]
    # A weighted absolute residual is proportional to
    # |d-y| / median_train + |d-y| / y. No test-derived constants.
    w *= 1 / scale + 1 / y
    return w / w.mean()


def _learn(x, y, rooms, mixes, query):
    model = HistGradientBoostingRegressor(
        loss='absolute_error', learning_rate=.09, max_iter=42, max_depth=3,
        max_leaf_nodes=7, min_samples_leaf=128, max_bins=64, l2_regularization=3.,
        early_stopping=False, random_state=SEED)
    model.fit(x, y, sample_weight=_weights(y, rooms, mixes))
    # Fixed extrapolation guard, determined only by the other training rooms.
    low, high = np.quantile(x, [.005, .995], axis=0)
    trusted = ((query < low) | (query > high)).sum(axis=1) <= 3
    return model.predict(query), trusted


def _errors(truth, pred):
    # Evaluate both partners on exactly the same rows at centimetre resolution.
    cm = np.rint(truth * 100)
    require((cm > 0).all() and np.isfinite(pred).all(), 'Bad distances')
    difference = np.abs(np.rint(pred * 100) - cm)
    return np.array([difference.mean() / 100., (difference / cm).mean()])


def _decision(room_diffs, macro_diff):
    n = len(room_diffs)
    require(n >= 3, 'Too few independent rooms')
    # Both errors must improve together. Test the influence of every room.
    return dict(room_mean_better=bool((room_diffs.mean(axis=0) < 0).all()),
                two_thirds_improve=bool(3 * (room_diffs < 0).all(axis=1).sum() >= 2 * n),
                stable_after_removing_any_room=bool(((room_diffs.sum(0)-room_diffs) < 0).all()),
                class_macro_not_worse=bool((macro_diff <= 0).all()))


def diagnose(room_names, data):
    x, gt, cls, room, mix, baseline, matched, single = data
    require(len(room_names) >= 3 and np.isfinite(x).all(), 'Invalid calibration data')
    rows = []
    acoustic = np.full(len(gt), np.nan)
    blend = baseline.copy()
    for r, name in enumerate(room_names):
        train, valid = room != r, (room == r) & matched
        require(valid.any() and train.any(), f'Insufficient eligible frames in {name}')
        require(not np.intersect1d(mix[train], mix[valid]).size, 'Cross-room leakage')
        estimate, trusted = _learn(x[train], gt[train], room[train], mix[train], x[valid])
        acoustic[valid] = estimate
        apply = trusted & single[valid]
        delta = np.where(apply, FRACTION * (estimate - baseline[valid]), 0.)
        blend[valid] += delta
        record = dict(room=str(name), train_single=int(train.sum()), held_single=int((room == r).sum()),
                      matched=int(valid.sum()), adjusted=int(apply.sum()))
        for tag, d in zip(METHODS, (baseline, acoustic, blend)):
            mae, rde = _errors(gt[valid], d[valid])
            record[tag+'_mae_m'], record[tag+'_rde'] = float(mae), float(rde)
        for metric in ('mae_m', 'rde'):
            record['delta_'+metric] = record['blend_'+metric] - record['temporal_'+metric]
        rows.append(record)
        print('Held out', name, 'paired frames', record['matched'], flush=True)
    classes = np.unique(cls[matched])
    summary = {}
    for tag, d in zip(METHODS, (baseline, acoustic, blend)):
        room_avg = np.mean([[r[tag+'_mae_m'], r[tag+'_rde']] for r in rows], axis=0)
        class_scores = []
        for k in classes:
            keep = matched & (cls == k)
            class_scores.append(_errors(gt[keep], d[keep]))
        summary[tag] = dict(room_mean=room_avg.tolist(), class_macro=np.mean(class_scores, 0).tolist(),
                            all_pairs=_errors(gt[matched], d[matched]).tolist())
    changes = np.array([[r['delta_mae_m'], r['delta_rde']] for r in rows])
    macro = np.subtract(summary['blend']['class_macro'], summary['temporal']['class_macro'])
    criteria = _decision(changes, macro)
    report = dict(scope='fold3_only_leave_one_room_out', manifest=MANIFEST,
                  n_clips=N, n_rooms=len(rows), n_mixes=int(np.unique(mix).size),
                  n_single=len(gt), n_matched=int(matched.sum()), classes=classes.tolist(),
                  adjusted=sum(r['adjusted'] for r in rows), fraction=FRACTION,
                  metrics=['mae_m', 'rde_ratio'], methods=summary, criteria=criteria,
                  supports_further_study=all(criteria.values()),
                  caveat='ReCoOP may have seen every fold3 room. This is an internal diagnostic only.')
    return report, rows


def run(feat_dir, views_dir, out, threads=8):
    require(1 <= threads <= 16, 'Use between 1 and 16 CPU threads')
    start = time.perf_counter()
    with threadpool_limits(limits=threads, user_api='openmp'), threadpool_limits(limits=1, user_api='blas'):
        report, rows = diagnose(*_collect(feat_dir, views_dir))
    report['elapsed_s'] = time.perf_counter() - start
    report['cal_views_sha256'] = digest(views_dir/'cal_views.npy')
    out.mkdir(exist_ok=True, parents=True)
    with (out/'rooms.csv.tmp').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'rooms.csv.tmp').replace(out/'rooms.csv')
    report['rooms_sha256'] = digest(out/'rooms.csv')
    (out/'diagnostic.json.tmp').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    (out/'diagnostic.json.tmp').replace(out/'diagnostic.json')
    print(json.dumps(report, allow_nan=False), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('feat-dir', 'views-dir', 'out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--threads', default=8, type=int)
    run(**vars(p.parse_args()))
