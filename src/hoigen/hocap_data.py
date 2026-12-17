"""HO-Cap egocentric InterField test set (scripts_data/hocap_build_testset.py) as a dataset.

Samples have the same keys as HoiGenFieldDataset, so scripts_method/hoigen_field.py evaluates them unchanged, with
three differences:
- the ground-truth hands are stored vertices (`verts.r`, `verts.l`, world, metres; HO-Cap's own MANO), not MANO
  parameters: HO-Cap uses manopth with 45 PCA components and per-subject shapes;
- `present.r` / `present.l`: many HO-Cap sequences annotate one hand only; metrics skip a hand that is not annotated;
- the image is the whole 1280x720 HoloLens frame padded to a square (as ARCTIC's egocentric frames) and resized.
The frame's object is the one nearest to an annotated hand (`target`).
"""
from __future__ import annotations

import glob
import os.path as op
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Normalize

import common.data_utils as data_utils
from src.hoigen.field_data import IMG_NORM_MEAN, IMG_NORM_STD, object_interp

ROOT = "./data/hocap_data"


class HoCapFieldDataset(Dataset):
    def __init__(self, root: str = ROOT, template_frame: str = "urdf", subset: str = "all", hands: str = "both",
                 max_seqs: int = 0, img_res: int = 224, workers: int = 16):
        """template_frame: 'urdf' (= the object model's own frame) or 'rest' (hoi_gen's rest convention);
        subset: 'all' frames, 'contact' (an annotated hand within 5 mm of the target object) or 'bimanual' (both hands
        within 5 mm of it); hands: 'both' (only sequences annotating both hands, the default test set) or 'any'."""
        self.root, self.img_res = root, img_res
        files = sorted(glob.glob(op.join(root, "test", "seqs", "*.npz")))
        if hands == "both":
            files = [f for f in files if np.load(f)["hand_present"].all()]
        elif hands != "any":
            raise ValueError(hands)
        if max_seqs:
            files = files[:max_seqs]
        self.objects = {}
        with ThreadPoolExecutor(workers) as ex:
            seqs = list(ex.map(lambda f: dict(np.load(f)), files))
        for d in seqs:
            for o in d["object_ids"]:
                o = str(o)
                if o not in self.objects:
                    ob = np.load(op.join(root, "test", "objects", f"{o}.npz"))
                    n_sub = int(ob["n_sub"])
                    cano = ob["pts_cano"].astype(np.float32)
                    idx, w = object_interp(cano, n_sub)
                    self.objects[o] = {"cano": cano, "n_sub": n_sub, "knn_idx": idx, "knn_w": w}
        self.seqs, self.names = seqs, [op.basename(f)[:-4] for f in files]
        self.template_frame = template_frame
        index = []
        for si, d in enumerate(seqs):
            k = np.arange(len(d["frame_idx"]))
            if subset in ("contact", "bimanual"):
                dm = np.where(np.isinf(d["obj_min_dist"]), 9.0, d["obj_min_dist"])[k, d["target"][k]]  # [n, 2 hands]
                k = k[(dm.min(1) if subset == "contact" else dm.max(1)) < 0.005]
            elif subset != "all":
                raise ValueError(subset)
            index += [(si, int(i)) for i in k]
        self.index = np.array(index, np.int64)
        # frames kept per sequence are every `frame_step`-th HO-Cap frame (3: 10 fps); consecutive kept frames differ by it
        self.frame_step = int(min(np.diff(d["frame_idx"]).min() for d in seqs))
        self.normalize = Normalize(mean=IMG_NORM_MEAN, std=IMG_NORM_STD)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, k = self.index[i]
        d = self.seqs[si]
        j = int(d["frame_idx"][k])
        img = data_utils._read_img(op.join(self.root, "raw", str(d["image_dir"]), f"color_{j:06d}.jpg"))
        H, W = (int(x) for x in d["img_hw"])
        augm = {"rot": 0.0, "sc": 1.0, "pn": np.ones(3), "flip": 0}
        img = data_utils.rgb_processing(False, img, [W / 2.0, H / 2.0], max(H, W) / 200.0, augm, self.img_res)
        img = self.normalize(torch.from_numpy(img).float())

        t = int(d["target"][k])
        o = self.objects[str(d["object_ids"][t])]
        T = d["obj_poses"][k, t]
        obj = o["cano"] @ T[:3, :3].T + T[:3, 3]
        sub = o["cano"][: o["n_sub"]]
        if self.template_frame == "rest":
            sub = sub @ d["rest_rot"][t].T
        elif self.template_frame != "urdf":
            raise ValueError(self.template_frame)
        targets = {
            "verts.r": d["verts_r"][k], "verts.l": d["verts_l"][k],
            "present.r": np.float32(d["hand_present"][0]), "present.l": np.float32(d["hand_present"][1]),
            "object.v": obj.astype(np.float32),
            "is_valid": np.float32(d["is_valid"][k]),
            "right_valid": np.float32(d["right_valid"][k]), "left_valid": np.float32(d["left_valid"][k]),
        }
        meta = {"v0.o": (sub - sub.mean(0)).astype(np.float32), "knn_idx": o["knn_idx"], "knn_w": o["knn_w"],
                "seq": self.names[si], "j": j, "seq_idx": int(si), "object_id": str(d["object_ids"][t])}
        return {"img": img}, targets, meta
