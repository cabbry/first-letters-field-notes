"""Read regions of public zarr v2 arrays over HTTP, with a per-chunk disk cache.

Each downloaded chunk is stored as-is under ``<cache>/<prefix>/<level>/<z.y.x>``; a chunk missing from the bucket (HTTP 403/404) is remembered
by an empty file, so two neighbouring reads never fetch the same chunk twice. ``cache=None`` (or ``FLFN_CACHE=0``) disables the cache.
"""
from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np

from . import config

_DEFAULT = object()


def _cache_root(cache) -> str | None:
    if cache is _DEFAULT:
        cache = config.CACHE
    return None if cache in (None, "", "0") else cache


class Level:
    """One resolution level of a zarr v2 array on the bucket: ``Level(prefix, level)`` reads ``<bucket>/<prefix>/<level>/``."""

    _totals = {"network_chunks": 0, "network_bytes": 0, "cache_hits": 0, "absent_chunks": 0}
    _lock = threading.Lock()

    def __init__(self, prefix: str, level: int = 0, cache: str | None = _DEFAULT, bucket: str | None = None, threads: int = 16):
        self.base = (bucket or config.BUCKET) + prefix.rstrip("/") + f"/{level}/"
        root = _cache_root(cache)
        parts = [p for p in prefix.strip("/").split("/") if p not in ("", ".", "..")]
        self.folder = os.path.join(root, *parts, str(level)) if root else None
        self.threads = threads
        self._stats = {k: 0 for k in Level._totals}
        meta = None
        if self.folder and os.path.exists(os.path.join(self.folder, "zarray.json")):
            with open(os.path.join(self.folder, "zarray.json")) as f:
                meta = json.load(f)
        if meta is None:
            meta = json.loads(urllib.request.urlopen(self.base + ".zarray", timeout=60).read())
            if self.folder:
                os.makedirs(self.folder, exist_ok=True)
                self._write(os.path.join(self.folder, "zarray.json"), json.dumps(meta).encode())
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        self.fill = meta.get("fill_value") or 0
        self.sep = meta.get("dimension_separator", ".")
        self.codec = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None

    @staticmethod
    def _write(path: str, data: bytes) -> None:
        tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)

    def _count(self, key: str, n: int = 1) -> None:
        with Level._lock:
            self._stats[key] += n
            Level._totals[key] += n

    def stats(self) -> dict:
        """Counters for this level: chunks and bytes read over the network, cache hits, absent chunks."""
        return dict(self._stats)

    @classmethod
    def total_stats(cls) -> dict:
        """Same counters summed over every Level of the process."""
        return dict(cls._totals)

    @staticmethod
    def summary(s: dict) -> str:
        return "%d chunks from the network (%.0f MiB), %d from the cache" % (s["network_chunks"], s["network_bytes"] / 2 ** 20, s["cache_hits"])

    def _cache_file(self, idx) -> str | None:
        return os.path.join(self.folder, ".".join(str(i) for i in idx)) if self.folder else None

    def chunk(self, idx: tuple[int, int, int]) -> np.ndarray:
        """One whole chunk, from the cache or the network; the fill value if the chunk does not exist."""
        fc = self._cache_file(idx)
        raw = None
        if fc and os.path.exists(fc):
            with open(fc, "rb") as f:
                raw = f.read()
            self._count("cache_hits")
            if not raw:
                return np.full(self.chunks, self.fill, self.dtype)
        if raw is None:
            url = self.base + self.sep.join(str(i) for i in idx)
            for attempt in range(4):
                try:
                    raw = urllib.request.urlopen(url, timeout=120).read()
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in (403, 404):
                        self._count("absent_chunks")
                        if fc:
                            self._write(fc, b"")
                        return np.full(self.chunks, self.fill, self.dtype)
                    if attempt == 3:
                        raise
                except Exception:
                    if attempt == 3:
                        raise
            self._count("network_chunks")
            self._count("network_bytes", len(raw))
            if fc:
                self._write(fc, raw)
        buf = self.codec.decode(raw) if self.codec else raw
        return np.frombuffer(buf, self.dtype).reshape(self.chunks)

    def present(self, idx: tuple[int, int, int]) -> bool:
        """True if the chunk is already in the cache (to count what a read would cost on the network)."""
        fc = self._cache_file(idx)
        return bool(fc) and os.path.exists(fc)

    def read(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """The box [z0:z1, y0:y1, x0:x1] (bounds must lie inside the array)."""
        lo, hi = (z0, y0, x0), (z1, y1, x1)
        out = np.zeros([h - l for l, h in zip(lo, hi)], self.dtype)
        ranges = [range(l // c, (h - 1) // c + 1) for l, h, c in zip(lo, hi, self.chunks)]
        todo = [(a, b, c) for a in ranges[0] for b in ranges[1] for c in ranges[2]]

        def one(idx):
            data = self.chunk(idx)
            src, dst = [], []
            for i, l, h, c in zip(idx, lo, hi, self.chunks):
                s, e = max(l, i * c), min(h, (i + 1) * c)
                src.append(slice(s - i * c, e - i * c))
                dst.append(slice(s - l, e - l))
            out[tuple(dst)] = data[tuple(src)]

        with ThreadPoolExecutor(self.threads) as ex:
            list(ex.map(one, todo))
        return out


def list_keys(prefix: str, bucket: str | None = None) -> list[tuple[str, int]]:
    """All (key, size) pairs under a prefix of the bucket."""
    b = bucket or config.BUCKET
    keys, tok = [], None
    while True:
        u = b + "?list-type=2&prefix=" + urllib.parse.quote(prefix)
        if tok:
            u += "&continuation-token=" + urllib.parse.quote(tok)
        x = urllib.request.urlopen(u, timeout=120).read().decode()
        keys += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", x)]
        m = re.search(r"<NextContinuationToken>([^<]*)<", x)
        if not m:
            return keys
        tok = m.group(1)


def list_dirs(prefix: str, bucket: str | None = None) -> list[str]:
    """Immediate sub-prefixes ("folders") of a prefix of the bucket."""
    u = (bucket or config.BUCKET) + "?list-type=2&delimiter=/&prefix=" + urllib.parse.quote(prefix)
    x = urllib.request.urlopen(u, timeout=120).read().decode()
    return re.findall(r"<CommonPrefixes><Prefix>([^<]*)</Prefix>", x)


def fetch(prefix: str, dest: str, bucket: str | None = None, threads: int = 16) -> tuple[int, int]:
    """Download every key under `prefix` into `dest` (files of the right size are skipped). -> (number of keys, bytes downloaded)."""
    b = bucket or config.BUCKET
    keys = [k for k in list_keys(prefix, b) if not k[0].endswith("/")]

    def one(item):
        key, size = item
        out = os.path.join(dest, key[len(prefix):].replace("/", os.sep))
        if os.path.exists(out) and os.path.getsize(out) == size:
            return 0
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(b + urllib.parse.quote(key), out)
                return size
            except Exception:
                if attempt == 3:
                    raise
        return 0

    with ThreadPoolExecutor(threads) as ex:
        total = sum(ex.map(one, keys))
    return len(keys), total


def find_paths(vol: config.Volume, surface_pattern: str = "m7") -> tuple[str | None, str]:
    """Prefixes of the full-resolution surface prediction (a ``<volume_id>...-L0-...<pattern>...zarr`` folder; the last match wins, None
    if there is none) and of the masked scan (``volumes/<volume_id>...masked.zarr``)."""
    surf = None
    for d in list_dirs(f"{vol.scroll}/representations/predictions/surfaces/"):
        name = d.rstrip("/").split("/")[-1]
        if name.startswith(vol.volume_id) and "-L0-" in name and name.endswith(".zarr") and surface_pattern in name:
            surf = d.rstrip("/")
    scan = [d.rstrip("/") for d in list_dirs(f"{vol.scroll}/volumes/")
            if d.split("/")[-2].startswith(vol.volume_id) and d.rstrip("/").endswith("masked.zarr")][0]
    return surf, scan
