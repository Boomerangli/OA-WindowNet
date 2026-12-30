"""Build a reproducible, room-disjoint manifest for the real development folds."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from itertools import product
from pathlib import Path

from .config import AUDIO

SPLITS = ("inner_train", "inner_val", "dev_test")
Room = tuple[str, int]
STEM = re.compile(
    r"fold(?P<fold>\d+)_room(?P<room>\d+)_mix(?P<mix>\d+)_deg(?P<deg>-?\d+)_start(?P<start>\d+)"
)


def parse_filename(path: str | Path) -> dict[str, int]:
    match = STEM.fullmatch(Path(path).stem)
    if not match:
        raise ValueError(f"Invalid clip filename: {path}")
    return {k: int(v) for k, v in match.groupdict().items()}


def _index(root: Path, extension: str) -> dict[str, Path]:
    paths = {}
    for path in sorted(root.glob(f"dev-*/*.{extension}")):
        if path.stem in paths:
            raise ValueError(f"Duplicate basename: {paths[path.stem]} and {path}")
        paths[path.stem] = path
    return paths


def _frame_support(path: Path) -> Counter:
    # Multiple simultaneous instances of one class count as one active frame.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows, None)
        active = {(int(row[0]), int(row[1])) for row in rows if row}
    if any(f < 0 or not (0 <= c < AUDIO["nb_classes"]) for f, c in active):
        raise ValueError(f"Invalid frame or class in {path}")
    return Counter(c for f, c in active if f < AUDIO["label_frames"])


def _validation_rooms(counts: Counter, support: dict[Room, Counter]) -> set[Room]:
    sony, tau = ([r for r in sorted(counts) if r[0] == site] for site in ("sony", "tau"))
    total = sum(support.values(), Counter())
    n = counts.total()

    def candidates(groups):
        for group in groups:
            size = sum(counts[r] for r in group)
            val = sum((support[r] for r in group), Counter())
            if size == n or any(val[c] >= total[c] for c in total):
                continue
            # Integer distance from 20% avoids floating-point tie breaks.
            score = (len(val), -abs(5 * size - n), *(-r[1] for r in group))
            yield 12 * n <= 100 * size <= 30 * n, score, group

    pairs = list(candidates(product(sony, tau)))
    if not pairs and min(len(sony), len(tau)) < 2:
        pairs = list(candidates((r,) for r in sorted(counts)))
    if not pairs:
        raise ValueError("No non-empty room split retains every fold3 class in inner_train")
    return set(max(pairs, key=lambda item: item[:2])[2])


def build_split_manifest(data_root: str | Path, manifest_path: str | Path | None = "features/split_manifest.json") -> dict:
    """Read the official folds. Pass None for a read-only preflight."""
    root = Path(data_root)
    wavs = _index(root / "stereo_dev", "wav")
    csvs = _index(root / "metadata_dev", "csv")
    orphans = wavs.keys() ^ csvs.keys()
    if orphans:
        raise ValueError(f"Orphan WAV/CSV: {min(orphans)}")

    records = []
    train_counts = Counter()
    train_support = {}
    test_rooms = set()
    for stem, wav in sorted(wavs.items()):
        label = csvs[stem]
        folder = re.fullmatch(r"dev-(train|test)-(sony|tau)", wav.parent.name)
        if not folder or label.parent.name != wav.parent.name:
            raise ValueError(f"Invalid or mismatched directories: {wav}, {label}")
        partition, site = folder.groups()
        info = parse_filename(wav)
        if info["fold"] != (3 if partition == "train" else 4):
            raise ValueError(f"Fold mismatch: {wav}")
        room = (site, info["room"])
        frames = _frame_support(label)
        if partition == "train":
            train_counts[room] += 1
            train_support.setdefault(room, Counter()).update(frames.keys())
        else:
            test_rooms.add(room)
        clip = dict(info, stem=stem, site=site, wav=wav.relative_to(root).as_posix(),
                    csv=label.relative_to(root).as_posix(),
                    cluster_id=f"{site}_room{room[1]}_mix{info['mix']}")
        records.append((clip, room, frames))

    if not test_rooms or not train_counts:
        raise ValueError("Both fold3 and fold4 are required")
    if test_rooms.intersection(train_counts):
        raise ValueError("Room overlap between fold3 and fold4")
    val_rooms = _validation_rooms(train_counts, train_support)
    rooms = {"inner_train": train_counts.keys() - val_rooms, "inner_val": val_rooms,
             "dev_test": test_rooms}
    splits, stats = {}, {}
    for name, selected in rooms.items():
        clips = []
        frame_counts, clip_counts = Counter(), Counter()
        for clip, room, frames in records:
            if room in selected:
                clips.append(clip)
                frame_counts.update(frames)
                clip_counts.update(frames.keys())
        splits[name] = clips
        classes = range(AUDIO["nb_classes"])
        stats[name] = dict(num_clips=len(clips), rooms=sorted(selected),
                           frame_support=[frame_counts[c] for c in classes],
                           clip_support=[clip_counts[c] for c in classes])

    payload = json.dumps(dict(splits=splits, stats=stats), sort_keys=True, separators=(",", ":")).encode("utf-8")
    if manifest_path is None:
        return _decode_manifest(payload)
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return load_split_manifest(path)


def load_split_manifest(manifest_path: str | Path) -> dict:
    """Attach the SHA-256 of the exact file bytes without a self-referential field."""
    return _decode_manifest(Path(manifest_path).read_bytes())


def _decode_manifest(payload: bytes) -> dict:
    manifest = json.loads(payload)
    manifest["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=Path("features/split_manifest.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    manifest = build_split_manifest(args.data_root, args.manifest)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "split_manifest.json").write_bytes(args.manifest.read_bytes())
    print(manifest["manifest_sha256"], manifest["stats"])


if __name__ == "__main__":
    main()
