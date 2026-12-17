"""Build an egocentric InterField test set from HO-Cap (HoloLens PV view, real images, objects unseen in ARCTIC/hoi_gen).

Input: `--raw` in HO-Cap's layout (annotations from poses/calibration/models zips; frames from
scripts_data/hocap_fetch_ego.py). Run in arctic_env; HO-Cap's MANO (manopth) is imported from `--manopth`.

Per sequence (`<out>/seqs/<subject>__<seq>.npz`), at the downloaded frames (every `--stride`-th of 30 fps):
  frame_idx            [N]        HO-Cap frame index (image raw/<subject>/<seq>/hololens_*/color_XXXXXX.jpg)
  hand_present         [2]        right, left annotated in this sequence (HO-Cap's mano_sides)
  verts_r, verts_l     [N,778,3]  MANO vertices, world, metres (HO-Cap's MANO: manopth, 45 PCA, per-subject betas)
  joints2d_r/_l        [N,21,2]   projected joints (px), joints3d_cam_r/_l [N,21,3]
  right_valid, left_valid [N]     present, wrist + >= 3 joints in the image (ARCTIC's rule)
  object_ids           [O]        objects in the sequence; obj_poses [N,O,4,4] (object model -> world)
  obj_min_dist         [N,O,2]    closest hand vertex to each object's template points, per hand (m; inf if absent)
  target               [N]        the object nearest to an annotated hand: the frame's InterField object
  multi_object         [N]        the two hands are each within 1 cm of a different object
  is_valid             [N]        the target's centre projects into the image
  world_to_cam [N,4,4], K [3,3], img_hw: HoloLens PV camera (OpenCV)
  rest_rot             [O,3,3]    template rotation into the hoi_gen 'rest' convention (object's first-frame
                                  orientation; HO-Cap's world (z up) re-axed to hoi_gen's up and camera facing)
Per object (`<out>/objects/<object_id>.npz`): pts_cano [4000,3] FPS surface points of cleaned_mesh_10000.obj (the
first 600 = network input), diameter, extent.

  python scripts_data/hocap_build_testset.py --stride 3
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import os.path as op
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import trimesh
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path = ["."] + sys.path
from src.hoigen.objects import farthest_point_order  # noqa: E402

A = None


def quat_to_mat(q7):
    """HO-Cap pose (x, y, z, w, tx, ty, tz) -> 4x4."""
    q7 = np.asarray(q7, np.float64)
    T = np.tile(np.eye(4), q7.shape[:-1] + (1, 1))
    T[..., :3, :3] = Rotation.from_quat(q7[..., :4].reshape(-1, 4)).as_matrix().reshape(q7.shape[:-1] + (3, 3))
    T[..., :3, 3] = q7[..., 4:]
    return T


def read_K(path):
    d = yaml.safe_load(open(path))["color"]
    return np.array([[d["fx"], 0, d["ppx"]], [0, d["fy"], d["ppy"]], [0, 0, 1]], np.float64)


def hoigen_facing(root, stride=10):
    fw = np.stack([np.load(f)["world_to_cam"][0][2, :3] for f in sorted(glob.glob(op.join(root, "seqs",
                                                                                          "*.npz")))[::stride]])
    fw[:, 1] = 0
    m = (fw / np.linalg.norm(fw, axis=1, keepdims=True)).mean(0)
    return m / np.linalg.norm(m)


def frame(up, fwd):
    up = up / np.linalg.norm(up)
    f = fwd - up * (fwd @ up)
    f /= np.linalg.norm(f)
    return np.stack([np.cross(up, f), up, f], 1)


def build_object(obj_id):
    out_p = op.join(A.out, "objects", f"{obj_id}.npz")
    if op.exists(out_p):
        return
    m = trimesh.load(op.join(A.raw, "models", obj_id, "cleaned_mesh_10000.obj"), force="mesh", process=False)
    np.random.seed(0)  # trimesh 3.9 (arctic_env) samples with numpy's global generator
    dense, _ = trimesh.sample.sample_surface(m, A.n_dense)
    dense = np.asarray(dense)
    order = farthest_point_order(dense, A.n_points, start=int(np.argmin(dense[:, 2])))
    pts = dense[order].astype(np.float32)
    sub = pts[:A.n_sub]
    diam = float(np.max(np.linalg.norm(sub[:, None] - sub[None], axis=-1)))
    os.makedirs(op.dirname(out_p), exist_ok=True)
    np.savez_compressed(out_p, pts_cano=pts, n_sub=np.int32(A.n_sub), diameter=np.float32(diam),
                        extent=np.ptp(pts, 0).astype(np.float32), mesh=op.join("models", obj_id, "cleaned_mesh_10000.obj"))


_MANO = {}


def mano(side):
    if side not in _MANO:
        sys.path.insert(0, A.manopth)
        from manopth.manolayer import ManoLayer

        _MANO[side] = ManoLayer(side=side, mano_root=A.mano_root, flat_hand_mean=False, ncomps=45, use_pca=True)
    return _MANO[side]


def build_seq(seq_dir):
    subj, seq = seq_dir.split("/")[-2:]
    out_p = op.join(A.out, "seqs", f"{subj}__{seq}.npz")
    if op.exists(out_p):
        return out_p, "skip"
    meta = yaml.safe_load(open(op.join(seq_dir, "meta.yaml")))
    hl = meta["hololens"]["serial"]
    img_dir = op.join(seq_dir, hl)
    T = int(meta["num_frames"])
    js = np.array(sorted(int(f[6:12]) for f in os.listdir(img_dir) if f.startswith("color_") and f.endswith(".jpg")))
    js = js[js < T]
    pm = np.load(op.join(seq_dir, "poses_m.npy"))  # [2 (right, left), T, 51]
    po = np.load(op.join(seq_dir, "poses_o.npy"))  # [O, T, 7]
    pv = np.load(op.join(seq_dir, "poses_pv.npy"))  # [T, 7] camera -> world (OpenCV)
    betas = np.asarray(yaml.safe_load(open(op.join(A.raw, "calibration", "mano", f"{subj}.yaml")))["betas"], np.float32)
    K = read_K(op.join(A.raw, "calibration", "intrinsics", f"{hl}.yaml"))
    H, W = int(meta["hololens"]["pv_height"]), int(meta["hololens"]["pv_width"])
    sides = meta["mano_sides"]
    present = np.array(["right" in sides, "left" in sides])
    n = len(js)

    w2c = np.linalg.inv(quat_to_mat(pv[js]))
    out = {"frame_idx": js.astype(np.int32), "hand_present": present, "world_to_cam": w2c.astype(np.float32),
           "K": K.astype(np.float32), "img_hw": np.array([H, W]), "subject": subj, "seq": seq,
           "image_dir": op.relpath(img_dir, A.raw), "task_id": int(meta.get("task_id", -1))}
    V = {}
    for k, (side, s) in enumerate((("right", "r"), ("left", "l"))):
        if present[k]:
            p = torch.as_tensor(pm[k, js], dtype=torch.float32)
            with torch.no_grad():
                v, j = mano(side)(p[:, :48], torch.as_tensor(betas)[None].expand(n, 10), p[:, 48:51])
            v, j = (v / 1000.0).numpy(), (j / 1000.0).numpy()  # manopth works in mm
        else:
            v, j = np.zeros((n, 778, 3)), np.zeros((n, 21, 3))
        Jc = np.einsum("nij,npj->npi", w2c[:, :3, :3], j) + w2c[:, None, :3, 3]
        uv = np.einsum("ij,npj->npi", K, Jc / np.maximum(Jc[..., 2:3], 1e-6))[..., :2]
        ins = (uv[..., 0] >= 0) & (uv[..., 0] <= W - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1) & (Jc[..., 2] > 0)
        out[f"verts_{s}"] = v.astype(np.float32)
        out[f"joints2d_{s}"] = uv.astype(np.float32)
        out[f"joints3d_cam_{s}"] = Jc.astype(np.float32)
        out[f"{'right' if s == 'r' else 'left'}_valid"] = present[k] & ins[:, 0] & (ins.sum(1) >= 3)
        V[s] = v

    obj_ids = list(meta["object_ids"])
    Tw = quat_to_mat(po[:, js])  # [O,n,4,4]
    tmpl = [np.load(op.join(A.out, "objects", f"{o}.npz"))["pts_cano"].astype(np.float64) for o in obj_ids]
    dmin = np.full((n, len(obj_ids), 2), np.inf, np.float32)
    for oi, P in enumerate(tmpl):
        world = np.einsum("nij,pj->npi", Tw[oi, :, :3, :3], P) + Tw[oi, :, None, :3, 3]
        for k, s in enumerate(("r", "l")):
            if present[k]:
                dmin[:, oi, k] = [cKDTree(world[t]).query(V[s][t], k=1)[0].min() for t in range(n)]
    per_obj = dmin.min(2)
    target = per_obj.argmin(1)
    near_r, near_l = dmin[:, :, 0].argmin(1), dmin[:, :, 1].argmin(1)
    multi = present.all() & (dmin[:, :, 0].min(1) < 0.01) & (dmin[:, :, 1].min(1) < 0.01) & (near_r != near_l)
    centre = np.stack([np.einsum("ij,j->i", Tw[target[t], t, :3, :3], tmpl[target[t]].mean(0)) + Tw[target[t], t, :3, 3]
                       for t in range(n)])
    cc = np.einsum("nij,nj->ni", w2c[:, :3, :3], centre) + w2c[:, :3, 3]
    cuv = np.einsum("ij,nj->ni", K, cc / np.maximum(cc[:, 2:3], 1e-6))[:, :2]
    is_valid = (cc[:, 2] > 0) & (cuv[:, 0] >= 0) & (cuv[:, 0] <= W - 1) & (cuv[:, 1] >= 0) & (cuv[:, 1] <= H - 1)

    # rest convention: object's first-frame orientation, HO-Cap world (z up) re-axed to hoi_gen's
    up = np.array([0.0, 0.0, 1.0])
    R_align = frame(np.array([0.0, 1.0, 0.0]), A.hoigen_fwd) @ frame(up, w2c[0][2, :3]).T
    rest = np.stack([R_align @ Tw[oi, 0, :3, :3] for oi in range(len(obj_ids))]).astype(np.float32)

    out.update(object_ids=np.array(obj_ids), obj_poses=Tw.transpose(1, 0, 2, 3).astype(np.float32), obj_min_dist=dmin,
               target=target.astype(np.int16), multi_object=multi, is_valid=is_valid, rest_rot=rest,
               betas=betas)
    os.makedirs(op.dirname(out_p), exist_ok=True)
    np.savez_compressed(out_p, **out)
    return out_p, "ok"


def init(a):
    global A
    A = a
    torch.set_num_threads(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/hocap_data/raw")
    p.add_argument("--out", default="data/hocap_data/test")
    p.add_argument("--hoigen_root", default="data/hoigen_data")
    p.add_argument("--manopth", default="/data/lishiqi/agile-optim/.agile-setup/sources/manopth")
    p.add_argument("--mano_root", default="data/body_models/mano")
    p.add_argument("--n_points", type=int, default=4000)
    p.add_argument("--n_sub", type=int, default=600)
    p.add_argument("--n_dense", type=int, default=20000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--subjects", nargs="*", default=None, help="default: all subjects with frames")
    a = p.parse_args()
    a.hoigen_fwd = hoigen_facing(a.hoigen_root)
    seqs = sorted(d for d in glob.glob(op.join(a.raw, "subject_*", "*")) if op.exists(op.join(d, "meta.yaml")))
    if a.subjects:
        seqs = [d for d in seqs if d.split("/")[-2] in a.subjects]
    objs = sorted({o for d in seqs for o in yaml.safe_load(open(op.join(d, "meta.yaml")))["object_ids"]})
    print(f"{len(seqs)} sequences, {len(objs)} objects")
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a,)) as ex:
        list(ex.map(build_object, objs))
        for out_p, st in ex.map(build_seq, seqs):
            print(st, out_p, flush=True)
    json.dump({"stride": "see frame_idx", "n_points": a.n_points, "n_sub": a.n_sub}, open(op.join(a.out, "info.json"), "w"))


if __name__ == "__main__":
    main()
