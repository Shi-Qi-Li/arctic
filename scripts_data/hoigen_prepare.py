"""Prepare the hoi_gen egocentric MiniMax videos for InterField fine-tuning.

Stages (run in order; each skips sequences whose output exists, so a stage can be resumed):

  align    similarity of every generated frame to every render frame (ResNet-50 features) -> align/<seq>.npz
  objects  object template: 4000 surface points per object, per link, FPS-ordered     -> objects/<seq>.npz
  seqs     per-frame ground truth on the video's frames (time-aligned)                  -> seqs/<seq>.npz
  images   the kept video frames as JPEG                                                -> images/<seq>/<j:05d>.jpg

Run with an environment that has torch, torchvision, opencv, smplx, trimesh and yourdfpy (e.g. `hoir`):

  python scripts_data/hoigen_prepare.py --stage align --workers 16 --threads 8
"""
from __future__ import annotations

import argparse
import os
import os.path as op
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

sys.path = ["."] + sys.path
from src.hoigen import paths  # noqa: E402

STAGES = ("align", "objects", "seqs", "images", "kp")


def out_path(stage: str, seq: str) -> str:
    if stage == "images":
        return op.join(paths.OUT_ROOT, "images", seq, "done")
    return op.join(paths.OUT_ROOT, stage, f"{seq}.npz")


def save_npz(path: str, **arrays):
    os.makedirs(op.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- stages
def stage_align(seq: str, args):
    from src.hoigen.align import FPS_MOTION, FPS_VIDEO, NOMINAL_SLOPE, frame_features
    from src.hoigen.video import read_video, video_info

    f = paths.seq_files(seq)
    vi, ri = video_info(f["video"]), video_info(f["render"])
    assert round(vi["fps"]) == FPS_VIDEO and round(ri["fps"]) == FPS_MOTION, (vi, ri)
    with np.load(f["motion"]) as m:
        n_motion = int(m["num_frames"])
        assert int(m["fps"]) == FPS_MOTION
    video = read_video(f["video"])
    render = read_video(f["render"])
    assert len(render) == n_motion, (len(render), n_motion)
    n_keep = min(len(video), int(np.floor((n_motion - 1) / NOMINAL_SLOPE)) + 1)
    fv = frame_features(video[:n_keep], threads=args.threads)
    fr = frame_features(render, threads=args.threads)
    S = fv @ fr.T
    save_npz(out_path("align", seq), sim=S.astype(np.float16), n_video=len(video), n_keep=n_keep,
             n_motion=n_motion, video_hw=np.array(video.shape[1:3]), render_hw=np.array(render.shape[1:3]))


def stage_objects(seq: str, args):
    from src.hoigen.objects import build_template

    f = paths.seq_files(seq)
    with np.load(f["motion"]) as m:
        urdf = paths.object_urdf(str(m["object_urdf"]))
        links = [str(x) for x in m["object_link_names"]]
    tpl = build_template(urdf, links, n_points=args.n_obj_points, n_sub=args.n_obj_sub)
    save_npz(out_path("objects", seq), **tpl)


_CATALOG = None
_MANO = None


def catalog() -> dict:
    global _CATALOG
    if _CATALOG is None:
        import json

        _CATALOG = {}
        with open(op.join(paths.DATA_ROOT, "catalog.jsonl")) as fh:
            for line in fh:
                d = json.loads(line)
                _CATALOG[d["uid"].replace("/", "__")] = d
    return _CATALOG


def mano_layers() -> dict:
    global _MANO
    if _MANO is None:
        from hoi_gen.io.mano import mano_layer

        _MANO = {s: mano_layer(s) for s in ("right", "left")}
    return _MANO


def stage_seqs(seq: str, args):
    import torch

    from src.hoigen import gt
    from src.hoigen.align import NOMINAL_SLOPE, dtw_path, smooth_monotone
    from src.hoigen.objects import pose_points

    torch.set_num_threads(args.threads)
    f = paths.seq_files(seq)
    A = np.load(out_path("align", seq))
    O = np.load(out_path("objects", seq))
    m = np.load(f["motion"])
    mano = np.load(f["mano"])
    cam = np.load(f["camera"])
    n_motion = int(m["num_frames"])
    S = A["sim"].astype(np.float32)
    n = int(A["n_keep"])
    H, W = (int(x) for x in A["video_hw"])
    j = np.arange(n)

    # --- clock: nominal (video frame j shows motion frame 1.25 j) and the DTW re-timing
    nominal = np.minimum(NOMINAL_SLOPE * j, n_motion - 1)
    path = dtw_path(S, band=args.band, lam=args.lam)
    src_dtw = np.clip(smooth_monotone(path), 0, n_motion - 1)
    src = src_dtw if args.clock == "dtw" else nominal
    sim_used = S[j, np.round(src).astype(int)]
    z_used = (sim_used - S.mean(1)) / (S.std(1) + 1e-6)

    # --- interpolate the motion at src
    P = {}
    for side in ("right", "left"):
        P[f"{side}_global_orient"] = gt.slerp_rotvec(mano[f"{side}_global_orient"], src)
        P[f"{side}_hand_pose"] = gt.slerp_rotvec(mano[f"{side}_hand_pose"].reshape(n_motion, 15, 3), src
                                                 ).reshape(n, 45)
        P[f"{side}_transl"] = gt.lerp(mano[f"{side}_transl"], src)
        P[f"{side}_betas"] = mano[f"{side}_betas"]
    link_poses = gt.slerp_rigid(m["object_link_poses"].astype(np.float64), src)
    w2c = gt.interp_camera(cam["world_to_cam"], src)
    K = cam["K"].copy()
    K[:2] *= W / float(cam["width"])
    assert abs(H / float(cam["height"]) - W / float(cam["width"])) < 1e-6

    # --- derived: joints, projections, validity, closest hand-object distance
    out = {}
    layers = mano_layers()
    for side, s in (("right", "r"), ("left", "l")):
        V, J = gt.mano_world(layers, P, side)
        uv, Jc = gt.project(J, w2c, K)
        out[f"joints2d_{s}"] = uv.astype(np.float32)
        out[f"joints3d_cam_{s}"] = Jc.astype(np.float32)
        out[f"{side}_valid"] = gt.hand_valid(uv, Jc, W, H)
        out[f"_V{s}"] = V
    obj = pose_points(O["pts_local"].astype(np.float64), O["link_idx"].astype(int), link_poses)
    uv_o, Xc_o = gt.project(obj, w2c, K)
    front = Xc_o[..., 2] > 0
    c2d = np.stack([np.where(front[k].any(), uv_o[k][front[k]].mean(0), np.array([-1.0, -1.0])) for k in range(n)])
    out["obj_center2d"] = c2d.astype(np.float32)
    out["is_valid"] = (c2d[:, 0] >= 0) & (c2d[:, 0] <= W - 1) & (c2d[:, 1] >= 0) & (c2d[:, 1] <= H - 1)
    out["min_dist_r"] = gt.min_dists(out.pop("_Vr"), obj)
    out["min_dist_l"] = gt.min_dists(out.pop("_Vl"), obj)

    near = np.clip(np.round(src).astype(int), 0, n_motion - 1)
    c = catalog().get(seq, {})
    save_npz(
        out_path("seqs", seq),
        # identity
        seq=seq, object_type=c.get("type", ""), object_family=c.get("family", ""), source=seq.split("__")[0],
        object_urdf=O["urdf"], video=f["video"], motion=f["motion"],
        # clock
        frame_idx=j.astype(np.int16), src=src.astype(np.float32), src_nominal=nominal.astype(np.float32),
        src_dtw=src_dtw.astype(np.float32), drift=(src_dtw - nominal).astype(np.float32), clock=args.clock,
        align_sim=sim_used.astype(np.float32), align_z=z_used.astype(np.float32),
        align_sim_nominal=S[j, np.round(nominal).astype(int)].astype(np.float32),
        fps_video=np.float32(24), fps_motion=np.float32(30), n_video=int(A["n_video"]), img_hw=np.array([H, W]),
        # ground truth (world: y up, metres)
        **{f"mano_{k}": v.astype(np.float32) for k, v in P.items()},
        obj_link_poses=link_poses.astype(np.float32), obj_link_names=m["object_link_names"],
        world_to_cam=w2c.astype(np.float32), K=K.astype(np.float32),
        hand_state=m["hand_state"][near], phase=m["phase"][near],
        **out,
    )


def stage_images(seq: str, args):
    import cv2

    from src.hoigen.video import read_video

    A = np.load(out_path("align", seq))
    n = int(A["n_keep"])
    frames = read_video(paths.seq_files(seq)["video"], rgb=False)
    d = op.join(paths.OUT_ROOT, "images", seq)
    os.makedirs(d, exist_ok=True)
    for j in range(n):
        cv2.imwrite(op.join(d, f"{j:05d}.jpg"), frames[j], [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
    open(out_path("images", seq), "w").write(f"{n}\n")


def stage_kp(seq: str, args):
    from src.hoigen.align import NOMINAL_SLOPE
    from src.hoigen.keypoints import detect_frames
    from src.hoigen.video import read_video

    f = paths.seq_files(seq)
    with np.load(f["motion"]) as m:
        n_motion = int(m["num_frames"])
    video = read_video(f["video"])
    n = min(len(video), int(np.floor((n_motion - 1) / NOMINAL_SLOPE)) + 1)  # same frames as stage_align keeps
    save_npz(out_path("kp", seq), **detect_frames(video[:n]))


STAGE_FN = {"align": stage_align, "objects": stage_objects, "seqs": stage_seqs, "images": stage_images,
            "kp": stage_kp}


def init_worker(threads: int):
    import cv2
    import torch

    cv2.setNumThreads(1)  # OpenCV's own pool would otherwise spawn a thread per core in every worker
    torch.set_num_threads(threads)


def run_one(job):
    stage, seq, args = job
    dst = out_path(stage, seq)
    if op.exists(dst) and not args.overwrite:
        return seq, "skip", 0.0
    t = time.time()
    try:
        STAGE_FN[stage](seq, args)
        return seq, "ok", time.time() - t
    except Exception:
        return seq, "FAIL " + traceback.format_exc(limit=3).replace("\n", " | "), time.time() - t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--seqs", nargs="*", help="sequence ids (default: all with a video)")
    p.add_argument("--seq_file", help="text file with one sequence id per line")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=8, help="torch threads per worker")
    p.add_argument("--overwrite", action="store_true")
    # objects
    p.add_argument("--n_obj_points", type=int, default=4000, help="object points (InterField: num_v_o)")
    p.add_argument("--n_obj_sub", type=int, default=600, help="subsampled object points (network input)")
    # seqs
    p.add_argument("--clock", choices=["dtw", "nominal"], default="dtw",
                   help="which video->motion clock the ground truth uses (both are stored)")
    p.add_argument("--band", type=int, default=90, help="DTW band around the nominal clock (motion frames)")
    p.add_argument("--lam", type=float, default=0.05, help="DTW weight of the slope prior")
    # images
    p.add_argument("--jpeg_quality", type=int, default=90)
    args = p.parse_args()
    if args.stage in ("objects", "seqs"):
        sys.path.append(paths.HOIGEN_REPO)

    seqs = args.seqs or (open(args.seq_file).read().split() if args.seq_file else paths.list_seqs())
    if args.limit:
        seqs = seqs[: args.limit]
    os.makedirs(paths.OUT_ROOT, exist_ok=True)
    log_p = op.join(paths.OUT_ROOT, f"log_{args.stage}.txt")
    print(f"[{args.stage}] {len(seqs)} sequences -> {paths.OUT_ROOT}", flush=True)
    jobs = [(args.stage, s, args) for s in seqs]
    n_ok = n_fail = 0
    t0 = time.time()
    with Pool(args.workers, initializer=init_worker, initargs=(args.threads,)) as pool, open(log_p, "a") as log:
        for k, (seq, status, dt) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            n_ok += status in ("ok", "skip")
            n_fail += status.startswith("FAIL")
            if status != "skip":
                log.write(f"{seq}\t{status}\t{dt:.1f}s\n")
                log.flush()
            if status.startswith("FAIL") or k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"[{args.stage}] {k}/{len(jobs)} ok={n_ok} fail={n_fail} elapsed={el/60:.1f}min "
                      f"eta={el/k*(len(jobs)-k)/60:.1f}min  last: {seq} {status[:300]}", flush=True)
    print(f"[{args.stage}] done: ok={n_ok} fail={n_fail}; log {log_p}")


if __name__ == "__main__":
    main()
