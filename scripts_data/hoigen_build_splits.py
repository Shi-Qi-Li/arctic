"""Train/val/test splits of the prepared hoi_gen data (after the `seqs`, `images` and `kp` stages of
`hoigen_prepare.py`).

Every sequence is a different object instance. Two protocols:

  inst  unseen instances: within each object type, instances are split ~80/10/10 (types with fewer than
        `--min_type_eval` instances stay in train), so val/test types are seen in training, instances are not;
  cat   unseen types: whole object types are held out (~10% of sequences for test, ~5% for val; the very large
        types stay in train).

Frames:
  - only video frames inside the motion (j < n_keep: frames 288..293 of the 294 lie past the motion's end);
  - `--trim_start/--trim_end` drop that many more video frames at each end (default 0: unlike ARCTIC, whose first
    and last 10 frames can be black, these videos are clean at both ends, and both ends are a rest pose);
  - a frame is *misaligned* when the hands detected in it (MediaPipe, `kp` stage) are on average more than
    `--max_kp_err` px from the ground-truth joints, or, when no hand is detected, when its feature similarity to the
    aligned render frame is below `--min_align_sim`. Misaligned frames are dropped from train and listed under
    "misaligned" for val/test (to be masked out like is_valid, so runs of consecutive frames stay whole);
  - a sequence is dropped when more than `--max_bad_frac` of its frames are misaligned (the generation diverged
    from the motion);
  - train keeps every `--train_stride`-th frame, val every `--val_stride`-th (it only monitors training), test every
    `--test_stride`-th (default 1: ARCTIC's acceleration metrics need consecutive frames).

Output: <out>/splits/<protocol>_<split>.json =
  {"seqs": [...], "frames": {seq: [j, ...]}, "misaligned": {seq: [j, ...]}, "types": [...], "args": {...}}
and <out>/splits/quality.csv (one row per sequence).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import os.path as op
import sys
import warnings

import numpy as np

sys.path = ["."] + sys.path
from src.hoigen import paths  # noqa: E402
from src.hoigen.keypoints import frame_error  # noqa: E402


def load_seq_stats(root: str) -> dict:
    stats = {}
    for fn in sorted(os.listdir(op.join(root, "seqs"))):
        if not fn.endswith(".npz") or ".tmp" in fn:
            continue
        seq = fn[:-4]
        with np.load(op.join(root, "seqs", fn)) as d:
            st = {
                "type": str(d["object_type"]),
                "family": str(d["object_family"]),
                "sim": d["align_sim"].astype(np.float32),
                "drift": d["drift"].astype(np.float32),
                "n": len(d["frame_idx"]),
                "kp_err": np.full(len(d["frame_idx"]), np.nan, np.float32),
                "has_kp": False,
                "has_img": op.exists(op.join(root, "images", seq, "done")),
            }
            kp_p = op.join(root, "kp", fn)
            if op.exists(kp_p):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    st["kp_err"] = frame_error(np.load(kp_p)["kp"], d["joints2d_r"], d["joints2d_l"])
                st["has_kp"] = True
        stats[seq] = st
    return stats


def misaligned_mask(st: dict, args) -> np.ndarray:
    e = st["kp_err"]
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(e), st["sim"] < args.min_align_sim, e > args.max_kp_err)


def split_inst(seqs_by_type: dict, rng, val_frac, test_frac, min_type_eval):
    out = {"train": [], "val": [], "test": []}
    for t in sorted(seqs_by_type):
        s = sorted(seqs_by_type[t])
        rng.shuffle(s)
        if len(s) < min_type_eval:
            out["train"] += s
            continue
        n_test = max(1, int(round(len(s) * test_frac)))
        n_val = max(1, int(round(len(s) * val_frac)))
        out["test"] += s[:n_test]
        out["val"] += s[n_test:n_test + n_val]
        out["train"] += s[n_test + n_val:]
    return {k: sorted(v) for k, v in out.items()}


def split_cat(seqs_by_type: dict, rng, val_frac, test_frac):
    types = sorted(seqs_by_type)
    rng.shuffle(types)
    total = sum(len(v) for v in seqs_by_type.values())
    out = {"train": [], "val": [], "test": []}
    acc = {"test": 0, "val": 0}
    for t in types:
        n = len(seqs_by_type[t])
        if n > 0.03 * total:  # very large types (laptop, eyeglasses, faucet, ...) stay in train
            out["train"] += seqs_by_type[t]
        elif acc["test"] < test_frac * total:
            out["test"] += seqs_by_type[t]
            acc["test"] += n
        elif acc["val"] < val_frac * total:
            out["val"] += seqs_by_type[t]
            acc["val"] += n
        else:
            out["train"] += seqs_by_type[t]
    return {k: sorted(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--protocols", nargs="+", default=["inst", "cat"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--test_frac", type=float, default=0.10)
    p.add_argument("--min_type_eval", type=int, default=5, help="inst: types with fewer instances stay in train")
    p.add_argument("--trim_start", type=int, default=0)
    p.add_argument("--trim_end", type=int, default=0)
    p.add_argument("--max_kp_err", type=float, default=30.0, help="px at 480x480")
    p.add_argument("--min_align_sim", type=float, default=0.05, help="fallback when no hand is detected")
    p.add_argument("--max_bad_frac", type=float, default=0.5)
    p.add_argument("--train_stride", type=int, default=1)
    p.add_argument("--val_stride", type=int, default=4)
    p.add_argument("--test_stride", type=int, default=1)
    p.add_argument("--allow_missing", action="store_true", help="build splits even if some stages are incomplete")
    args = p.parse_args()

    stats = load_seq_stats(paths.OUT_ROOT)
    n_all = len(paths.list_seqs())
    n_img = sum(st["has_img"] for st in stats.values())
    n_kp = sum(st["has_kp"] for st in stats.values())
    print(f"{len(stats)}/{n_all} sequences with ground truth, {n_img} with images, {n_kp} with keypoints")
    if not args.allow_missing and not (len(stats) == n_all and n_img == n_all and n_kp == n_all):
        sys.exit("incomplete: finish the seqs/images/kp stages first, or pass --allow_missing")

    out_dir = op.join(paths.OUT_ROOT, "splits")
    os.makedirs(out_dir, exist_ok=True)
    by_type = collections.defaultdict(list)
    dropped = []
    with open(op.join(out_dir, "quality.csv"), "w") as f:
        f.write("seq,type,family,n_frames,kp_detected_frac,kp_err_median_px,misaligned_frac,max_abs_drift,"
                "median_align_sim,kept\n")
        for s, st in sorted(stats.items()):
            bad = misaligned_mask(st, args)
            keep = st["has_img"] and bad.mean() <= args.max_bad_frac
            det = ~np.isnan(st["kp_err"])
            med = float(np.median(st["kp_err"][det])) if det.any() else float("nan")
            f.write(f"{s},{st['type']},{st['family']},{st['n']},{det.mean():.3f},{med:.1f},{bad.mean():.3f},"
                    f"{np.abs(st['drift']).max():.1f},{np.median(st['sim']):.3f},{int(keep)}\n")
            if keep:
                by_type[st["type"]].append(s)
            else:
                dropped.append(s)
    print(f"dropped {len(dropped)} sequences (> {args.max_bad_frac:.0%} of frames misaligned, or no images)")
    with open(op.join(out_dir, "dropped_seqs.txt"), "w") as f:
        f.write("\n".join(sorted(dropped)) + "\n")

    for proto in args.protocols:
        rng = np.random.default_rng(args.seed)
        if proto == "inst":
            sp = split_inst(by_type, rng, args.val_frac, args.test_frac, args.min_type_eval)
        elif proto == "cat":
            sp = split_cat(by_type, rng, args.val_frac, args.test_frac)
        else:
            raise ValueError(proto)
        for split, seqs in sp.items():
            stride = {"train": args.train_stride, "val": args.val_stride, "test": args.test_stride}[split]
            frames, misaligned = {}, {}
            n_bad = 0
            for s in seqs:
                st = stats[s]
                j = np.arange(args.trim_start, st["n"] - args.trim_end)
                j = j[j % stride == 0]
                bad = misaligned_mask(st, args)[j]
                n_bad += int(bad.sum())
                if split == "train":  # drop them
                    frames[s] = j[~bad].tolist()
                else:  # keep runs of consecutive frames (acceleration metrics); mask these like is_valid
                    frames[s] = j.tolist()
                    misaligned[s] = j[bad].tolist()
            n_frames = sum(len(v) for v in frames.values())
            types = sorted({stats[s]["type"] for s in seqs})
            with open(op.join(out_dir, f"{proto}_{split}.json"), "w") as f:
                json.dump({"seqs": seqs, "frames": frames, "misaligned": misaligned, "types": types,
                           "args": vars(args)}, f)
            print(f"{proto}_{split}: {len(seqs)} seqs, {len(types)} types, {n_frames} frames "
                  f"(stride {stride}; {n_bad} misaligned: {'dropped' if split == 'train' else 'listed'})")


if __name__ == "__main__":
    main()
