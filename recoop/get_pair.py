"""Download the two public ReCoOP checkpoints. Run: python recoop/get_pair.py weights

Resume HTTP ranges in a private cache. Legacy name-NNN.tmp files can seed
the cache but are never modified. A bad assembly retires that generation;
the next attempt starts with fresh ranges. Final .pth files are never replaced.
"""
import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.parse import urlparse
import urllib.request as u

LFS = "https://github.com/mohrsalt/SELD_For_Stereo_Audio.git/info/lfs/objects/batch"
items = {
    "doa": ("ec8a9154d8487c1350c7442230b53dd442d8112d1be65ee5c101b8c1370daed4", 175607810),
    "sde": ("c6aaf4079a7b58781462a78845875ea2b5f59f6bc72f2c20f04634325221a6f8", 141485782),
}
CHUNK = 4 * 1024**2
ATTEMPTS = 4
RANGE_RETRIES = 3


def href(oid, size):
    body = json.dumps(dict(operation="download", transfers=["basic"],
                           objects=[dict(oid=oid, size=size)])).encode()
    req = u.Request(LFS, data=body, headers={"User-Agent":"git-lfs/3.6",
        "Content-Type":"application/vnd.git-lfs+json", "Accept":"application/vnd.git-lfs+json"})
    with u.urlopen(req, timeout=18) as response:
        record = json.load(response)["objects"][0]
    url = record["actions"]["download"]["href"]
    parsed = urlparse(url)
    if (record.get("oid") != oid or record.get("size", size) != size or parsed.scheme != "https"
            or not (parsed.hostname or "").endswith(".githubusercontent.com")):
        raise ValueError("Unexpected Git LFS object or URL")
    return url


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _existing(target, size, oid):
    if target.is_symlink():
        raise FileExistsError(f"拒绝写入符号链接 {target}")
    if not target.exists():
        return False
    if target.is_file() and target.stat().st_size == size and _digest(target) == oid:
        return True
    raise FileExistsError(
        f"{target} 已存在且与公开权重不符，原文件未改动。请另存旧文件或选择新的下载目录。")


def _cache(output, name, oid):
    folder = output / f".recoop-lfs-{name}-{oid[:16]}"
    if folder.is_symlink():
        raise FileExistsError(f"拒绝使用符号链接缓存 {folder}")
    folder.mkdir(exist_ok=True)
    generation = 0
    while (folder / f"{generation}.invalid").is_file():
        generation += 1
    return folder, generation


def _parts(output, name, folder, generation, size):
    for i, start in enumerate(range(0, size, CHUNK)):
        length = min(CHUNK, size-start)
        path = folder / f"{generation}-{i:03d}.part"
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
            raise FileExistsError(f"不安全的缓存位置 {path}")
        # Older versions saved chunks next to the target. Import a private
        # copy once, so that a mismatched legacy chunk cannot poison retries.
        legacy = output / f"{name}-{i:03d}.tmp"
        if (generation == 0 and not path.exists() and not legacy.is_symlink()
                and legacy.is_file() and 0 < legacy.stat().st_size <= length):
            with legacy.open("rb") as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        yield path, start, length


def _length(path):
    return path.stat().st_size if path.exists() else 0


def _fill(url, size, path, start, length):
    end = start + length - 1
    for attempt in range(RANGE_RETRIES):
        have = _length(path)
        if have >= length:
            return
        begin = start + have
        req = u.Request(url, headers={"Range":f"bytes={begin}-{end}", "Accept-Encoding":"identity"})
        try:
            with u.urlopen(req, timeout=38) as response:
                if (response.status != 206
                        or response.headers.get("Content-Range") != f"bytes {begin}-{end}/{size}"):
                    raise ValueError("Unexpected byte range")
                with path.open("ab") as target:
                    remaining = length - have
                    while remaining:
                        buf = response.read(min(65536, remaining))
                        if not buf:
                            break
                        if len(buf) > remaining:
                            raise ValueError("Oversized byte range")
                        target.write(buf)
                        remaining -= len(buf)
        except (OSError, http.client.HTTPException, ValueError) as error:
            # Do not expose short-lived signed URLs in logs.
            print("分块读取失败", path.name, type(error).__name__, flush=True)
        if _length(path) == length:
            return
        if attempt + 1 < RANGE_RETRIES:
            time.sleep(1 + 3 * attempt)
    raise RuntimeError(f"分块下载未完成 {path.name}")


def _commit(staging, final):
    """Atomically publish within one directory without replacing an existing file."""
    if os.name == "nt":
        # On Windows rename refuses an existing destination. NTFS hard links
        # are not needed, including on a drive that denies their creation.
        os.rename(staging, final)
    else:
        # POSIX rename would replace the destination. Use atomic link instead.
        os.link(staging, final)


def _publish(parts, final, size, oid):
    """Join into a fresh file, then publish without clobbering another writer."""
    joined = tempfile.NamedTemporaryFile(mode="wb", dir=final.parent, prefix=f".{final.name}-",
                                         suffix=".part", delete=False)
    staging = Path(joined.name)
    try:
        with joined:
            for path, _, _ in parts:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, joined)
            joined.flush()
            os.fsync(joined.fileno())
        if staging.stat().st_size != size or _digest(staging) != oid:
            return False
        try:
            _commit(staging, final)
        except FileExistsError:
            _existing(final, size, oid)
        except OSError as error:
            raise RuntimeError("无法安全发布权重，请检查目录权限。Linux 下需要支持硬链接。") from error
        return True
    finally:
        # The only path removed is our own freshly created private staging file.
        staging.unlink(missing_ok=True)


def fetch(name, output):
    oid, size = items[name]
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    final = output / (name + ".pth")
    if _existing(final, size, oid):
        print("已核验，复用", final, flush=True)
        return
    folder, generation = _cache(output, name, oid)
    for attempt in range(ATTEMPTS):
        parts = list(_parts(output, name, folder, generation, size))
        overlong = any(_length(p) > n for p, _, n in parts)
        pending = [part for part in parts if _length(part[0]) < part[2]]
        if pending and not overlong:
            try:
                url = href(oid, size)
            except (OSError, http.client.HTTPException, KeyError, IndexError,
                    TypeError, ValueError) as error:
                print("无法取得下载地址", name, type(error).__name__, flush=True)
                if attempt + 1 < ATTEMPTS:
                    time.sleep(5)
                continue
            print(f"{name} 缺少 {len(pending)}/{len(parts)} 个完整分块", flush=True)
            with cf.ThreadPoolExecutor(max_workers=5) as pool:
                jobs = [pool.submit(_fill, url, size, *part) for part in pending]
                failed = False
                for task in cf.as_completed(jobs):
                    try:
                        task.result()
                    except RuntimeError:
                        failed = True
            if failed:
                continue
        if not overlong and _publish(parts, final, size, oid):
            print("权重已核验", final, flush=True)
            return
        # LFS publishes a whole-file digest only. All ranges in a mismatched
        # generation are suspect; retain them but never reuse them on retry.
        marker = folder / f"{generation}.invalid"
        with marker.open("x", encoding="ascii") as f:
            f.write(oid + "\n")
        print(f"{name} 缓存校验未通过，已隔离该批分块。", flush=True)
        generation += 1
    raise RuntimeError(f"{name} 下载未完成。已保留可续传分块，请再次运行相同命令。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args(argv).directory
    for name in items:
        fetch(name, root)


if __name__ == "__main__":
    main()
