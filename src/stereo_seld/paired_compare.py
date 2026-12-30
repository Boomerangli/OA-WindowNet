"""Compare five full-frame SELD runs on shared recording clusters.

Usage: python -m stereo_seld.paired_compare OUTPUT_DIR --draws 2000
Each OUTPUT_DIR/<model>/clusters.npz stores a Unicode vector 'keys' and
additive float64 'stats' in metrics._STAT_NAMES order (distance in cm).
The model names in a contrast are ordered B-A, as in head2head.py.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

MODELS = ("M7", "MSI", "MSIC", "Early", "Concat")
PAIRS = tuple(("M7", name) for name in MODELS[1:]) + (
    ("MSIC", "MSI"), ("Concat", "Early"),
)
INTERVALS = (("f20_pct", "pp"), ("doae_deg", "deg"), ("rde_ratio", "ratio"))
COUNTS = ("TP", "FP", "FP_spatial", "FN", "DE_TP")
SEED = 202503
EPS = np.finfo(float).eps


def read_clusters(root,models=MODELS):
    """Check the original pairing, then sort IDs as in diagnostics.weighted_scores."""
    keys = None
    matrices = {}
    for name in models:
        path = root / name / "clusters.npz"
        with np.load(path, allow_pickle=False) as bundle:
            ids, stats = bundle["keys"], bundle["stats"]
        if ids.ndim != 1 or not ids.size or ids.dtype.kind != "U":
            raise ValueError(f"{path}: expected a nonempty Unicode vector of cluster IDs")
        if np.unique(ids).size != ids.size or np.any(np.char.strip(ids) == ""):
            raise ValueError(f"{path}: duplicate or empty cluster ID")
        if stats.shape != (len(ids), 8, 13) or stats.dtype != np.float64:
            raise ValueError(f"{path}: expected float64 stats with shape ({len(ids)}, 8, 13)")
        if not np.isfinite(stats).all() or (stats < 0).any():
            raise ValueError(f"{path}: invalid counts or error totals")
        if keys is None:
            keys = ids
            order = np.argsort(keys)
        elif not np.array_equal(ids, keys):
            raise ValueError(f"{path}: cluster IDs or ordering disagree with M7")
        matrices[name] = stats[order]
    return matrices


def scores(totals):
    """Vectorized macro scoring of [samples, 8, classes] additive totals."""
    tp, fp, spatial, fn, matched, angle, cm, relative = totals.transpose(1, 0, 2)
    valid = (matched > 0).sum(axis=1)

    def macro(errors):
        each = np.where(matched > 0, errors / (matched + EPS), 0.0)
        return each.sum(axis=1) / np.where(valid > 0, valid, np.nan)

    # F20 includes all classes. The other macro means use matched classes only.
    f = tp / (EPS + tp + spatial + 0.5 * (fp + fn))
    return dict(f20_pct=100 * f.mean(axis=1), doae_deg=macro(angle),
                diste_m=macro(cm) / 100, rde_ratio=macro(relative),
                valid_loc_classes=valid)


def pairwise(points, n_clusters, draws):
    for b, a in PAIRS:
        if b not in points or a not in points:
            continue
        for metric, unit in INTERVALS:
            delta = points[b][metric] - points[a][metric]
            sample = delta[1:][np.isfinite(delta[1:])]
            lo, hi = np.percentile(sample, [2.5, 97.5]) if sample.size else (np.nan, np.nan)
            yield dict(contrast=f"{b}-{a}", metric=metric, unit=unit,
                       delta_point=delta[0], ci_lo=lo, ci_hi=hi,
                       valid_draws=sample.size, total_draws=draws,
                       valid_classes_a=points[a]["valid_loc_classes"][0],
                       valid_classes_b=points[b]["valid_loc_classes"][0],
                       inference_note="conditional_on_observed_dev_test_rooms",
                       bootstrap_seed=SEED, n_clusters=n_clusters)


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare(root, draws=2000, models=MODELS):
    root = Path(root)
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required")
    matrices = read_clusters(root,models)
    n = len(matrices["M7"])
    rng = np.random.default_rng(SEED)
    # Use common weights for all models. Row 0 is the unresampled estimate.
    resamples = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    weights = np.vstack([np.ones(n), resamples])
    points, summary, classwise = {}, [], []
    for name, matrix in matrices.items():
        totals = (weights @ matrix.reshape(n, -1)).reshape(-1, 8, 13)
        points[name] = scores(totals)
        summary.append(dict(model=name, n_clusters=n,
                            **{k: v[0] for k, v in points[name].items()}))
        each = scores(totals[0].T[:, :, None])
        for i in range(13):
            classwise.append(dict(model=name, class_id=i, **{k: v[i] for k, v in each.items()},
                                  **dict(zip(COUNTS, totals[0, :5, i]))))
    pairs = list(pairwise(points, n, draws))
    write_table(root / "summary.csv", summary)
    write_table(root / "classwise.csv", classwise)
    write_table(root / "pairwise.csv", pairs)
    print(f"{len(summary)} models, {n} clusters, {draws} paired draws, "
          f"{len(pairs)} intervals saved in {root}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--fafs",action="store_true")
    args = parser.parse_args(argv)
    compare(args.output_dir, args.draws, MODELS[:3] if args.fafs else MODELS)


if __name__ == "__main__":
    main()
