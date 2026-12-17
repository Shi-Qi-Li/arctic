"""Read members of a large remote zip over HTTP range requests, without downloading the whole archive."""
from __future__ import annotations

import io
import time
import zipfile

import requests


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests (follows redirects on every request, so expiring
    signed download URLs behind a stable share link keep working). Reads are cached in `block`-sized chunks."""

    def __init__(self, url: str, block: int = 1 << 20, retries: int = 5):
        self.url, self.block, self.retries = url, block, retries
        self.session = requests.Session()
        r = self._get(0, 0)
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self._cache = {}

    def _get(self, start, end):
        for k in range(self.retries):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120,
                                     allow_redirects=True)
                if r.status_code == 206:
                    return r
                raise IOError(f"HTTP {r.status_code}")
            except Exception:
                if k == self.retries - 1:
                    raise
                time.sleep(2 ** k)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _block(self, i):
        if i not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            s = i * self.block
            self._cache[i] = self._get(s, min(s + self.block, self.size) - 1).content
        return self._cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n > 4 * self.block:  # large read: one request, uncached
            data = self._get(self.pos, self.pos + n - 1).content
        else:
            out, p = [], self.pos
            while p < self.pos + n:
                b = self._block(p // self.block)
                o = p - (p // self.block) * self.block
                take = min(len(b) - o, self.pos + n - p)
                out.append(b[o:o + take])
                p += take
            data = b"".join(out)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(HttpRangeFile(url))


def read_member(f: HttpRangeFile, info: zipfile.ZipInfo, extra_guess: int = 64) -> bytes:
    """One member's bytes in (usually) a single range request: the local header, the name, the extra field and the
    data, then decompressed (stored or deflated members)."""
    import struct
    import zlib

    name_len = len(info.filename.encode("utf-8"))
    start = info.header_offset
    buf = f._get(start, start + 30 + name_len + extra_guess + info.compress_size - 1).content
    n, e = struct.unpack("<HH", buf[26:30])
    off = 30 + n + e
    if len(buf) < off + info.compress_size:
        buf += f._get(start + len(buf), start + off + info.compress_size - 1).content
    data = buf[off:off + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported compression {info.compress_type} for {info.filename}")
