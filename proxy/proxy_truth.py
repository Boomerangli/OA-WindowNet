"""Build sparse full-frame labels for additive, synchronous fold-3 mixtures.

Import with the project's recoop/ on PYTHONPATH. This module reads only the
selected training CSVs. It never opens waveforms or evaluation-fold labels.
"""

import operator
from pathlib import Path
import re

import numpy as np

from recmetrics import Truth, load_truth


_CLUSTER = re.compile(r"([A-Za-z0-9_-]+)_room([0-9]+)_mix([0-9]+)")
_CELLS = 50 * 13


def _index(row, key, size):
    value = row.get(key)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Invalid clip index {key}")
    try:
        i = operator.index(value)
    except TypeError as error:
        raise ValueError(f"Expected integer clip index {key}") from error
    if not 0 <= i < size:
        raise ValueError(f"Clip index {key} out of bounds: {i}")
    return i


def _identity(clip):
    if clip.get("fold") != 3:
        raise ValueError("Only fold 3 is permitted")
    match = _CLUSTER.fullmatch(str(clip.get("cluster_id", "")))
    if not match or not clip.get("csv"):
        raise ValueError("Expected a site_roomN_mixM cluster ID and CSV path")
    site, room, mix = match.groups()
    room, mix = int(room), int(mix)
    if (clip.get("site", site) != site or int(clip.get("room", room)) != room
            or int(clip.get("mix", mix)) != mix):
        raise ValueError("Conflicting site, room or mixture metadata")
    return f"{site}_room{room}", mix


def merge(clips, plan, data_root) -> Truth:
    """Merge without clipping multiplicities, relabeling or moving the frame grid.

    Output clip i is exactly plan[i]. Every label in either input contributes
    once, even when CSV source IDs or all annotation values coincide. A stable
    within-cell tie follows input a, then b and each file's original row order.
    Room groups prevent re-used recordings crossing grouped validation splits.
    """
    if not len(clips) or not len(plan):
        raise ValueError("Empty clip list or mixing plan")
    # Validate the entire plan before opening any label. Never wrap negative indices.
    identities = [_identity(c) for c in clips]
    pairs, rooms = [], []
    for i, row in enumerate(plan):
        a, b = (_index(row, k, len(clips)) for k in ("a", "b"))
        (ra, ma), (rb, mb) = identities[a], identities[b]
        if ra != rb or ma == mb or Path(clips[a]["csv"]) == Path(clips[b]["csv"]):
            raise ValueError(f"Plan row {i} needs different mixes in the same site and room")
        pairs.append((a, b))
        rooms.append(ra)

    # A recording may be present in several pairs. Read its labels just once.
    used, relative = np.unique(np.asarray(pairs, dtype=np.intp), return_inverse=True)
    relative = relative.reshape(-1, 2)
    source = load_truth([clips[i] for i in used], data_root)
    if (not np.isfinite(source.angles).all() or not np.isfinite(source.cm).all()
            or (source.cm < 0).any()):
        raise ValueError("Invalid reference angle or distance")
    bounds = np.searchsorted(source.cells, np.arange(len(used)+1) * _CELLS)
    lengths = np.diff(bounds)[relative]
    starts = bounds[relative.ravel()]
    sizes = lengths.ravel()
    # Gather contiguous sparse groups; no expansion to a dense multi-track tensor.
    indices = np.arange(sizes.sum()) + np.repeat(starts - (np.cumsum(sizes) - sizes), sizes)
    pair_ids = np.repeat(np.arange(len(plan), dtype=np.int32), lengths.sum(axis=1))
    cells = pair_ids * _CELLS + source.cells[indices] % _CELLS
    order = np.argsort(cells, kind="stable")
    cells, indices = cells[order], indices[order]
    keys, group = np.unique(rooms, return_inverse=True)
    stop = source.stop[relative].max(axis=1)
    # Preserve the Truth schema. The proxy experiment itself scores all 50 frames.
    compat = (cells // 13) % 50 < stop[cells // _CELLS]
    return Truth(keys, group.ravel(), stop, cells, source.angles[indices], source.cm[indices], compat)
