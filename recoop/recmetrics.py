"""Single-track CPU scoring, matching stereo_seld.metrics and paired_compare.py.

Input order is the dev_test manifest order. Predictions are discretized to
integer degrees and centimetres before matching. Input distances are in metres.
"""
import csv
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STAT_NAMES = ("TP", "FP", "FP_spatial", "FN", "DE_TP",
              "total_AngE", "total_DistE", "total_RelDistE")


def _fold(degrees):
    a = (degrees + 180.0) % 360.0 - 180.0
    return np.where(a < -90, -180 - a, np.where(a > 90, 180 - a, a))


@dataclass
class Truth:
    keys: np.ndarray
    cluster: np.ndarray
    stop: np.ndarray
    cells: np.ndarray
    angles: np.ndarray
    cm: np.ndarray
    compat: np.ndarray


def load_truth(manifest_clips, data_root):
    """Cache sparse reference events, preserving CSV order within each cell."""
    root = Path(data_root)
    keys, cluster = np.unique([c["cluster_id"] for c in manifest_clips], return_inverse=True)
    if not len(keys):
        raise ValueError("Empty test manifest")
    stop = np.zeros(len(manifest_clips), dtype=np.int32)
    cells, angles, cm = array("i"), array("d"), array("d")
    for i, clip in enumerate(manifest_clips):
        with (root / clip["csv"]).open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            next(rows, None)
            for row in rows:
                if not row:
                    continue
                frame, cls = int(row[0]), int(row[1])
                if frame < 0 or not 0 <= cls < 13:
                    raise ValueError(f"Invalid label in {clip['csv']}")
                stop[i] = max(stop[i], frame)
                if frame >= 50:
                    continue
                cells.append((50 * i + frame) * 13 + cls)
                angles.append(float(row[3]))
                cm.append(float(row[4]))
    order = np.argsort(np.asarray(cells), kind="stable")
    cells = np.asarray(cells)[order]
    keep = (cells // 13) % 50 < stop[cells // 650]
    return Truth(keys, cluster, stop, cells, _fold(np.asarray(angles)[order]),
                 np.asarray(cm)[order], keep)


def score_arrays(truth, active, azimuth_deg, distance_m, policy="full_50_frames"):
    """Return sorted Unicode cluster keys and additive (clusters, 8, 13) stats.

    active is a binary mask, not a probability. A wrong location is FP_spatial
    and still contributes to the three localization errors. Repeated references
    in one cell use minimum folded angular cost, with a stable first-row tie.
    """
    active, az, meters = map(np.asarray, (active, azimuth_deg, distance_m))
    n, k = len(truth.cluster), len(truth.keys)
    if any(x.shape != (n, 50, 13) for x in (active, az, meters)):
        raise ValueError(f"Expected shape ({n}, 50, 13)")
    if active.dtype != np.bool_:
        if not ((active == 0) | (active == 1)).all():
            raise ValueError("Threshold activity probabilities before scoring")
        active = active.astype(bool)
    if policy == "full_50_frames":
        allowed = slice(None)
        counts = active.sum(axis=1)
    elif policy == "official_compat":
        # The upper bound is the last annotated index, exclusively.
        allowed = truth.compat
        counts = active.sum(axis=1, where=np.arange(50)[None, :, None] < truth.stop[:, None, None])
    else:
        raise ValueError(f"Unknown policy: {policy}")

    stats = np.zeros((k, 8, 13), np.float64)
    np.add.at(stats[:, 1], truth.cluster, counts)
    cells = truth.cells[allowed]
    def bins(flat):
        return truth.cluster[flat // 650] * 13 + flat % 13
    stats[:, 3] = np.bincount(bins(cells), minlength=k*13).reshape(k, 13)
    hits = active.flat[cells]
    if not hits.any():
        return truth.keys, stats

    refs = cells[hits]
    estimate = _fold(np.rint(az.flat[refs].astype(np.float64)))
    error = np.abs(truth.angles[allowed][hits] - estimate)
    # One prediction per cell: pick the first minimum of each consecutive group.
    starts = np.r_[0, np.flatnonzero(np.diff(refs)) + 1]
    if len(starts) == len(refs):
        choice = slice(None)
    else:
        minima = np.minimum.reduceat(error, starts)
        best = np.flatnonzero(error == np.repeat(minima, np.diff(np.r_[starts, len(refs)])))
        choice = best[np.r_[True, np.diff(refs[best]) != 0]]
    refs, error = refs[choice], error[choice]
    predicted = np.rint(np.maximum(0.0, meters.flat[refs].astype(np.float64)) * 100.0)
    if not (np.isfinite(error).all() and np.isfinite(predicted).all()):
        raise ValueError("Nonfinite matched prediction")
    actual = truth.cm[allowed][hits][choice]
    absolute = np.abs(actual - predicted)
    relative = absolute / (actual + np.finfo(float).eps)
    good = (error <= 20) & (relative <= 1)
    idx = bins(refs)
    for column, values in ((0, good), (4, None), (5, error), (6, absolute), (7, relative)):
        stats[:, column] = np.bincount(idx, weights=values, minlength=k*13).reshape(k, 13)
    stats[:, 1] -= stats[:, 4]
    stats[:, 3] -= stats[:, 4]
    stats[:, 2] = stats[:, 4] - stats[:, 0]
    return truth.keys, stats
