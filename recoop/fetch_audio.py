"""Download the official ONE-PEACE audio tensors with resumable ZIP CRC checks.

Run from the weights directory. Importing this module never accesses the network.
"""
import concurrent.futures as cf
import io
import json
from pathlib import Path
import struct
import subprocess as sp
import time
import zipfile
import zlib

import numpy as np

if __package__:
    from .describe_op import Descriptor
    from .opaudio import (OFFICIAL, SUBSET_HASHES, _audio_array, _file_digest,
                          audio_shapes, validate_audio_subset)
else:
    from describe_op import Descriptor
    from opaudio import (OFFICIAL, SUBSET_HASHES, _audio_array, _file_digest,
                         audio_shapes, validate_audio_subset)

URL = "https://one-peace-shanghai.oss-accelerate.aliyuncs.com/one-peace.pt"
LENGTH = 15556854388
EA = "6D40078154FCC32B4DED6942F2FF3596-400"
ROOT = Path("audio_tensors")


def get(start, end):
    size = end + 1 - start
    for attempt in range(5):
        r = sp.run(["curl", "-sfSL", "--max-filesize", str(size), "--connect-timeout", "12",
                    "--max-time", "150", "--range", f"{start}-{end}", "-H", f'If-Match: "{EA}"',
                    URL], stdout=sp.PIPE, stderr=sp.PIPE)
        if r.returncode == 0 and len(r.stdout) == size:
            return r.stdout
        print("Retry", start, end, r.returncode, len(r.stdout), r.stderr[:100], flush=True)
        time.sleep(3 + attempt * 3)
    raise RuntimeError("Range download incomplete")


class Tail(io.BytesIO):
    """Expose the ZIP central directory at its original absolute offset."""
    def __init__(self, tail):
        super().__init__(tail)
        self.offset = LENGTH - len(tail)

    def tell(self):
        return super().tell() + self.offset

    def seek(self, n, whence=0):
        if whence == 0:
            n -= self.offset
        return super().seek(n, whence) + self.offset


def _member(buf, start, info):
    h = info.header_offset - start
    if info.compress_type != zipfile.ZIP_STORED or h < 0 or buf[h:h+4] != b"PK\x03\x04":
        raise ValueError(f"Unexpected ZIP header for {info.filename}")
    name_len, extra_len = struct.unpack_from("<HH", buf, h + 26)
    pos = h + 30 + name_len + extra_len
    chunk = memoryview(buf)[pos:pos + info.file_size]
    if len(chunk) != info.file_size or zlib.crc32(chunk) != info.CRC:
        raise ValueError(f"ZIP CRC or length mismatch for {info.filename}")
    return chunk


def _catalog(spec, metadata_path):
    with zipfile.ZipFile(Tail(get(LENGTH - 230000, LENGTH - 1))) as z:
        archive = {r.filename: r for r in z.infolist()}
    info = archive["archive/data.pkl"]
    start = info.header_offset
    buf = get(start, min(LENGTH - 1, start + info.file_size + 255))
    meta = _member(buf, start, info)
    state = Descriptor(io.BytesIO(meta)).load()["model"]
    metadata_path.write_bytes(meta)
    selected = {}
    # Only these keys are consumed by the audio model. Older exports also
    # contain optional adapter tensors, which need not be removed or counted.
    for name, shape in spec.items():
        desc = state[name]
        storage = desc["storage"]
        info = archive["archive/data/" + storage[1]]
        dtype = np.dtype("<i8" if storage[0] == "LongStorage" else "<f4")
        if (tuple(desc["shape"]) != shape or info.compress_type != zipfile.ZIP_STORED
                or info.file_size != storage[3] * dtype.itemsize):
            raise ValueError(f"Unexpected storage for {name}")
        selected[name] = (info, desc, dtype)
    return selected


def _reusable(path, name, item):
    """Compare local values with the ZIP member in its original storage order."""
    if not path.is_file():
        return False
    info, desc, dtype = item
    try:
        array = _audio_array(path, name, tuple(desc["shape"]))
    except (OSError, ValueError):
        return False
    if desc["offset"] or array.dtype != dtype or array.nbytes != info.file_size:
        return False
    # A transposed dense tensor can have a different layout in an NPY.
    order = sorted(range(array.ndim), key=desc["stride"].__getitem__, reverse=True)
    storage = np.ascontiguousarray(array.transpose(order))
    return zlib.crc32(storage) == info.CRC


def _groups(root, selected):
    groups = []
    for name, item in sorted(selected.items(), key=lambda pair: pair[1][0].header_offset):
        if _reusable(root / (name + ".npy"), name, item):
            continue
        info = item[0]
        start = info.header_offset
        end = min(start + info.file_size + 255, LENGTH - 1)
        if not groups or start > groups[-1][1] + 1000000 or end - groups[-1][0] > 48000000:
            groups.append([start, end, [name]])
        else:
            groups[-1][1] = max(end, groups[-1][1])
            groups[-1][2].append(name)
    return groups


def _download(group, root, selected):
    start, end, names = group
    buf = get(start, end)
    for name in names:
        info, desc, dtype = selected[name]
        chunk = _member(buf, start, info)
        data = np.ndarray(desc["shape"], dtype, buffer=chunk,
                          offset=dtype.itemsize * desc["offset"],
                          strides=tuple(dtype.itemsize * i for i in desc["stride"]))
        target = root / (name + ".npy")
        temp = target.with_suffix(".part")
        with temp.open("wb") as f:
            np.save(f, data, allow_pickle=False)
        temp.replace(target)
    return end - start + 1


def _publish(path, text):
    temp = path.with_suffix(".part")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def fetch(root=ROOT, arch=OFFICIAL):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    marker = root / "complete"
    hashes = root / SUBSET_HASHES
    if marker.is_file() and hashes.is_file() and marker.read_bytes().strip() == EA.encode():
        try:
            return validate_audio_subset(root, arch)
        except (ValueError, OSError):
            pass
    # Until final validation succeeds, interrupted or failed runs stay incomplete.
    marker.unlink(missing_ok=True)
    spec = audio_shapes(arch)
    selected = _catalog(spec, root.parent / "data-info.bin")
    groups = _groups(root, selected)
    print("Tensors / pending requests", len(spec), len(groups), flush=True)
    with cf.ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(_download, g, root, selected) for g in groups]
        for n, future in enumerate(cf.as_completed(futures), 1):
            future.result()
            if n % 20 == 0:
                print("Downloaded", n, "/", len(groups), flush=True)
    digests = {key: _file_digest(root / (key + ".npy")) for key in spec}
    _publish(hashes, json.dumps(digests, indent=2, sort_keys=True))
    count = validate_audio_subset(root, arch)
    _publish(marker, EA)
    return count


if __name__ == "__main__":
    print("Validated audio tensors", fetch(), flush=True)
