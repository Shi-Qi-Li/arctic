"""Rotations that put ARCTIC object templates into the hoi_gen 'rest' template convention.

hoi_gen models trained with `--template_frame rest` see each object's template in its resting orientation in the
hoi_gen world (y up, the egocentric camera facing roughly +z along the ground). For an ARCTIC sequence the same
template is: the object's world rotation at the sequence's first frame (canonical -> ARCTIC world), followed by the
change of axes that takes ARCTIC's world (z up) and its egocentric camera's ground-plane facing at that frame onto
hoi_gen's up axis and mean ground-plane camera facing.

  python scripts_data/hoigen_arctic_rest_rot.py --split p2_val   # -> data/hoigen_data/arctic_rest_rot_p2_val.npy
"""
from __future__ import annotations

import argparse
import glob
import os.path as op
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path = ["."] + sys.path
from src.hoigen import paths  # noqa: E402


def frame(up, fwd):
    """Orthonormal frame [right, up, forward] (columns) from an up vector and a forward direction."""
    up = up / np.linalg.norm(up)
    f = fwd - up * (fwd @ up)
    f /= np.linalg.norm(f)
    return np.stack([np.cross(up, f), up, f], 1)


def hoigen_facing(stride=10):
    fw = np.stack([np.load(f)["world_to_cam"][0][2, :3] for f in sorted(glob.glob(op.join(paths.OUT_ROOT, "seqs",
                                                                                          "*.npz")))[::stride]])
    fw[:, 1] = 0
    m = (fw / np.linalg.norm(fw, axis=1, keepdims=True)).mean(0)
    return m / np.linalg.norm(m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="p2_val")
    a = p.parse_args()
    target = frame(np.array([0.0, 1.0, 0.0]), hoigen_facing())
    data = np.load(f"./data/arctic_data/data/splits/{a.split}.npy", allow_pickle=True).item()["data_dict"]
    out = {}
    for seq, v in data.items():
        prm = v["params"]
        body_up = Rotation.from_rotvec(prm["smplx_global_orient"]).as_matrix()[:, :, 1].mean(0)  # ARCTIC world: z up
        src = frame(body_up, prm["world2ego"][0][2, :3])
        R_align = target @ src.T  # ARCTIC world -> hoi_gen-like world
        R_obj0 = Rotation.from_rotvec(prm["obj_rot"][0]).as_matrix()  # canonical -> ARCTIC world, first frame
        out[seq] = (R_align @ R_obj0).astype(np.float32)
    dst = op.join(paths.OUT_ROOT, f"arctic_rest_rot_{a.split}.npy")
    np.save(dst, out)
    print(f"{len(out)} sequences -> {dst}")


if __name__ == "__main__":
    main()
