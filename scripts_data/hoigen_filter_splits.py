"""Copy split files, dropping sequences whose median hand-keypoint error exceeds a threshold.

A sequence whose *median* detected-vs-ground-truth hand error is high has the generator's scene layout off as a
whole (e.g. the object drawn at a different size or place), so even its frames that pass the per-frame check are
unreliable. Everything else in the splits (sequence assignment, frames, misaligned lists) is kept as is, so results
stay comparable with the source splits.

  python scripts_data/hoigen_filter_splits.py --src splits --dst splits_v2 --max_median_kp_err 20
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import os.path as op
import sys

sys.path = ["."] + sys.path
from src.hoigen import paths  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="splits")
    p.add_argument("--dst", default="splits_v2")
    p.add_argument("--max_median_kp_err", type=float, default=20.0, help="px at 480x480")
    a = p.parse_args()
    src, dst = op.join(paths.OUT_ROOT, a.src), op.join(paths.OUT_ROOT, a.dst)
    os.makedirs(dst, exist_ok=True)
    with open(op.join(src, "quality.csv")) as f:
        rows = list(csv.DictReader(f))
    bad = {r["seq"] for r in rows if r["kp_err_median_px"] != "nan" and float(r["kp_err_median_px"]) > a.max_median_kp_err}
    with open(op.join(dst, "dropped_median_kp_err.txt"), "w") as f:
        f.write("\n".join(sorted(bad)) + "\n")
    for fn in sorted(glob.glob(op.join(src, "*_*.json"))):
        sp = json.load(open(fn))
        keep = [s for s in sp["seqs"] if s not in bad]
        sp["seqs"] = keep
        sp["frames"] = {s: v for s, v in sp["frames"].items() if s in keep}
        sp["misaligned"] = {s: v for s, v in sp.get("misaligned", {}).items() if s in keep}
        sp["args"] = {**sp.get("args", {}), "filtered_from": a.src, "max_median_kp_err": a.max_median_kp_err}
        json.dump(sp, open(op.join(dst, op.basename(fn)), "w"))
        print(f"{op.basename(fn)}: {len(keep)} seqs, {sum(len(v) for v in sp['frames'].values())} frames")
    print(f"dropped {len(bad)} sequences with median keypoint error > {a.max_median_kp_err} px")


if __name__ == "__main__":
    main()
