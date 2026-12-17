"""Fetch HO-Cap's egocentric (HoloLens PV) frames and per-sequence meta.yaml, without the 8 RealSense cameras.

Each subject zip (8-17 GB) is read over HTTP range requests (public Box links in HO-Cap's
config/hocap_recordings.yaml); only `<seq>/meta.yaml` and every `--stride`-th `<seq>/hololens_*/color_XXXXXX.jpg` are
downloaded, into HO-Cap's own layout under `--out` (so its toolkit can read them).

  python scripts_data/hocap_fetch_ego.py --stride 3 --out data/hocap_data/raw
"""
from __future__ import annotations

import argparse
import os
import os.path as op
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path = ["."] + sys.path
from src.hoigen.remote_zip import HttpRangeFile, read_member  # noqa: E402

HOCAP = os.environ.get("HOCAP_ROOT", "/data/lishiqi/HO-Cap")
FRAME = re.compile(r"^(subject_\d+/[^/]+)/(hololens_[^/]+)/color_(\d{6})\.jpg$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stride", type=int, default=3, help="keep every n-th frame (30 fps / 3 = 10 fps)")
    p.add_argument("--out", default="data/hocap_data/raw")
    p.add_argument("--subjects", nargs="*", default=[f"subject_{i}" for i in range(1, 10)])
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    urls = dict(line.strip().split(": ", 1) for line in open(op.join(HOCAP, "config/hocap_recordings.yaml")) if ": " in line)
    for subj in a.subjects:
        import zipfile

        f = HttpRangeFile(urls[subj])
        z = zipfile.ZipFile(f)
        want = []
        for info in z.infolist():
            if info.filename.endswith("/meta.yaml"):
                want.append(info)
            m = FRAME.match(info.filename)
            if m and int(m.group(3)) % a.stride == 0:
                want.append(info)
        todo = [i for i in want if not op.exists(op.join(a.out, i.filename))]
        print(f"{subj}: {f.size / 1e9:.1f} GB zip; {len(want)} files wanted, {len(todo)} to fetch "
              f"({sum(i.compress_size for i in todo) / 1e6:.0f} MB)", flush=True)

        def fetch(info):
            dst = op.join(a.out, info.filename)
            os.makedirs(op.dirname(dst), exist_ok=True)
            data = read_member(f, info)
            if len(data) != info.file_size:
                raise IOError(f"{info.filename}: got {len(data)} bytes, expected {info.file_size}")
            tmp = dst + ".part"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, dst)

        with ThreadPoolExecutor(a.threads) as ex:
            list(ex.map(fetch, todo))
        print(f"{subj}: done", flush=True)


if __name__ == "__main__":
    main()
