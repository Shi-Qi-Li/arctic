"""InterField training/evaluation dataset on the prepared hoi_gen data (see docs/data/hoigen.md).

A sample is one video frame. The image is the whole 480x480 frame, cropped and resized to 224 with ARCTIC's
egocentric augmentation (rotation, per-channel colour noise; no scaling for the egocentric camera). The ground
truth is returned as parameters (MANO, posed object points) and turned into InterField distances on the GPU
(`field_model.field_targets`), as ARCTIC's process_field does.

The object enters the network through its own template: the first 600 FPS points of its 4000 canonical surface
points, centred (`v0.o`), and the 4000 predicted distances come from those 600 by inverse-distance interpolation over
the 3 nearest template points (`knn_idx`, `knn_w`), since ARCTIC's learned 600->4000 upsampler is tied to the vertex
order of its 11 meshes.
"""
from __future__ import annotations

import json
import os.path as op
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset
from torchvision.transforms import Normalize

import common.data_utils as data_utils
from src.hoigen import paths

IMG_NORM_MEAN = [0.485, 0.456, 0.406]
IMG_NORM_STD = [0.229, 0.224, 0.225]


def object_interp(pts_cano: np.ndarray, n_sub: int, k: int = 3):
    """Indices [P,k] into the first n_sub points and weights [P,k] (inverse distance) for every point; a sub point
    maps to itself with weight 1."""
    return interp_weights(pts_cano[:n_sub], pts_cano, k)


def interp_weights(sub: np.ndarray, pts: np.ndarray, k: int = 3):
    """For each of pts [P,3]: indices [P,k] of its k nearest points in sub [S,3] and inverse-distance weights [P,k]
    (weight 1 on an exact match)."""
    d, idx = cKDTree(sub).query(pts, k=k)
    w = 1.0 / np.maximum(d, 1e-6)
    exact = d[:, 0] < 1e-9
    w[exact] = 0
    w[exact, 0] = 1
    w = w / w.sum(1, keepdims=True)
    return idx.astype(np.int64), w.astype(np.float32)


def rest_rotation(seq_npz) -> np.ndarray:
    """Rotation of the URDF root frame into the world at the sequence's first frame (the object resting on the
    table): turning the canonical template by it gives every object the same up axis (world +y) and facing."""
    with np.load(str(seq_npz["motion"])) as m:
        return m["object_base_pose"][0][:3, :3].astype(np.float32)


def _load_seq(seq: str, root: str, frames: list, template_frame: str = "urdf") -> dict:
    d = np.load(op.join(root, "seqs", f"{seq}.npz"))
    o = np.load(op.join(root, "objects", f"{seq}.npz"))
    js = np.asarray(frames, int)
    mano = np.concatenate([d[f"mano_{side}_{k}"][js] for side in ("right", "left")
                           for k in ("global_orient", "hand_pose", "transl")], 1).astype(np.float32)  # [n,102]
    n_sub = int(o["n_sub"])
    cano = o["pts_cano"].astype(np.float32)
    knn_idx, knn_w = object_interp(cano, n_sub)  # distances: unchanged by the template's rotation
    if template_frame == "rest":
        cano = cano @ rest_rotation(d).T
    elif template_frame != "urdf":
        raise ValueError(template_frame)
    return {
        "j": js,
        "mano": mano,
        "link_poses": d["obj_link_poses"][js][:, :, :3, :].astype(np.float32),  # [n,L,3,4]
        "is_valid": d["is_valid"][js].astype(np.float32),
        "right_valid": d["right_valid"][js].astype(np.float32),
        "left_valid": d["left_valid"][js].astype(np.float32),
        "pts_local": o["pts_local"].astype(np.float32),
        "link_idx": o["link_idx"].astype(np.int64),
        "v0_o": (cano[:n_sub] - cano[:n_sub].mean(0)).astype(np.float32),
        "knn_idx": knn_idx,
        "knn_w": knn_w,
        "img_hw": d["img_hw"],
    }


class HoiGenFieldDataset(Dataset):
    def __init__(self, split_file: str, train: bool, root: str | None = None, hands_mean: dict | None = None,
                 rot_factor: float = 30.0, noise_factor: float = 0.4, img_res: int = 224, max_seqs: int = 0,
                 workers: int = 32, template_frame: str = "urdf"):
        """template_frame: 'urdf' (the object's URDF root frame: up axis differs between sources) or 'rest' (turned
        into its resting orientation in the world, so every template has the same up axis)."""
        self.root = root or paths.OUT_ROOT
        with open(split_file) as f:
            sp = json.load(f)
        seqs = sp["seqs"][:max_seqs] if max_seqs else sp["seqs"]
        misaligned = sp.get("misaligned", {})
        with ThreadPoolExecutor(workers) as ex:
            data = list(ex.map(lambda s: _load_seq(s, self.root, sp["frames"][s], template_frame), seqs))
        self.seqs = seqs
        self.data = data
        # misaligned frames (val/test only) are kept but masked out of the metrics, like is_valid
        for s, d in zip(seqs, data):
            bad = set(misaligned.get(s, []))
            d["aligned"] = np.array([j not in bad for j in d["j"]], np.float32)
        self.index = np.concatenate([np.stack([np.full(len(d["j"]), i), np.arange(len(d["j"]))], 1)
                                     for i, d in enumerate(data)]).astype(np.int64)
        self.train = train
        self.rot_factor, self.noise_factor, self.img_res = rot_factor, noise_factor, img_res
        self.normalize = Normalize(mean=IMG_NORM_MEAN, std=IMG_NORM_STD)
        self.hands_mean = hands_mean  # {'r': [45], 'l': [45]}: ARCTIC layers add it, so subtract it from the pose

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, k = self.index[i]
        d = self.data[si]
        seq, j = self.seqs[si], int(d["j"][k])
        img = data_utils._read_img(op.join(self.root, "images", seq, f"{j:05d}.jpg"))
        H, W = (int(x) for x in d["img_hw"])
        augm = data_utils.augm_params(self.train, 0.0, self.noise_factor, self.rot_factor, 0.0)
        augm["sc"] = 1.0  # egocentric camera: no scaling (as ARCTIC)
        img = data_utils.rgb_processing(self.train, img, [W / 2.0, H / 2.0], max(H, W) / 200.0, augm, self.img_res)
        img = self.normalize(torch.from_numpy(img).float())

        T = d["link_poses"][k][d["link_idx"]]  # [P,3,4]
        obj = np.einsum("pij,pj->pi", T[:, :, :3], d["pts_local"]) + T[:, :, 3]
        m = d["mano"][k]
        hp_r, hp_l = m[3:48].copy(), m[54:99].copy()
        if self.hands_mean is not None:
            hp_r -= self.hands_mean["r"]
            hp_l -= self.hands_mean["l"]
        inputs = {"img": img}
        targets = {
            "mano.go.r": m[0:3], "mano.hp.r": hp_r, "mano.transl.r": m[48:51],
            "mano.go.l": m[51:54], "mano.hp.l": hp_l, "mano.transl.l": m[99:102],
            "object.v": obj.astype(np.float32),
            "is_valid": np.float32(d["is_valid"][k] * d["aligned"][k]),
            "right_valid": np.float32(d["right_valid"][k]),
            "left_valid": np.float32(d["left_valid"][k]),
        }
        meta = {"v0.o": d["v0_o"], "knn_idx": d["knn_idx"], "knn_w": d["knn_w"], "seq": seq, "j": j,
                "seq_idx": int(si), "aug_rot": np.float32(augm["rot"]), "aug_pn": augm["pn"].astype(np.float32)}
        return inputs, targets, meta
