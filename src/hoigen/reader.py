"""Read prepared hoi_gen data in the conventions of this repo (runs in arctic_env; no hoi_gen code needed).

    seq = HoiGenSeq("aoc__laptop_010")
    s = seq.frame(120)                          # one video frame: image path, MANO params (ARCTIC convention), ...
    tgt = field_targets(seq, [120, 121], mano)  # InterField GT distances, as src.callbacks.process_generic does

MANO: the stored hand_pose is absolute (flat-hand); ARCTIC's layers (common.body_models.build_mano_aa) add their
hands_mean, so the pose given to them is hand_pose - hands_mean. This reproduces hoi_gen's hand vertices to 1e-7 m.
The ground truth is in hoi_gen's world frame (y up, metres): the InterField distances do not depend on the frame.
"""
from __future__ import annotations

import os.path as op

import numpy as np
import torch

from src.hoigen import paths

FIELD_MAX = 0.1  # metres, as ARCTIC (args.max_dist / prepare_interfield)


class HoiGenSeq:
    def __init__(self, seq: str, root: str | None = None):
        root = root or paths.OUT_ROOT
        self.seq = seq
        self.root = root
        self.d = dict(np.load(op.join(root, "seqs", f"{seq}.npz")))
        self.obj = dict(np.load(op.join(root, "objects", f"{seq}.npz")))
        self.n = len(self.d["frame_idx"])

    def image_path(self, j: int) -> str:
        return op.join(self.root, "images", self.seq, f"{j:05d}.jpg")

    def mano_params(self, js, hands_mean: dict | None = None) -> dict:
        """{'r'|'l': dict(global_orient [B,3], hand_pose [B,45], transl [B,3], betas [B,10])}; hand_pose relative
        to hands_mean[side] when given (ARCTIC layers), absolute otherwise."""
        js = np.atleast_1d(js)
        out = {}
        for side, s in (("right", "r"), ("left", "l")):
            hp = self.d[f"mano_{side}_hand_pose"][js]
            if hands_mean is not None:
                hp = hp - hands_mean[s]
            out[s] = {
                "global_orient": self.d[f"mano_{side}_global_orient"][js],
                "hand_pose": hp,
                "transl": self.d[f"mano_{side}_transl"][js],
                "betas": np.broadcast_to(self.d[f"mano_{side}_betas"], (len(js), 10)).copy(),
            }
        return out

    def object_points(self, js) -> np.ndarray:
        """Object template points posed in the world [B, P, 3] (P = 4000; the first n_sub are the network input)."""
        T = self.d["obj_link_poses"][np.atleast_1d(js)][:, self.obj["link_idx"].astype(int)]  # [B,P,4,4]
        return np.einsum("bpij,pj->bpi", T[..., :3, :3], self.obj["pts_local"]) + T[..., :3, 3]

    def template(self) -> np.ndarray:
        """Canonical object points, centred (as ARCTIC's prepare_object_template) [P, 3]."""
        return self.obj["pts_cano"] - self.obj["pts_cano"][: int(self.obj["n_sub"])].mean(0)

    def frame(self, j: int) -> dict:
        d = self.d
        return {
            "imgname": self.image_path(j),
            "seq": self.seq,
            "j": int(j),
            "src": float(d["src"][j]),
            "K": d["K"],
            "world_to_cam": d["world_to_cam"][j],
            "joints2d_r": d["joints2d_r"][j],
            "joints2d_l": d["joints2d_l"][j],
            "is_valid": bool(d["is_valid"][j]),
            "right_valid": bool(d["right_valid"][j]),
            "left_valid": bool(d["left_valid"][j]),
            "align_sim": float(d["align_sim"][j]),
            "object_type": str(d["object_type"]),
        }


def build_mano_layers(device="cpu") -> dict:
    from common.body_models import build_mano_aa

    return {s: build_mano_aa(is_rhand=(s == "r")).to(device) for s in ("r", "l")}


@torch.no_grad()
def field_targets(seq: HoiGenSeq, js, mano: dict, device="cpu", field_max: float = FIELD_MAX) -> dict:
    """InterField targets for video frames js: dist.ro / dist.lo [B,778] (hand vertex -> nearest object point),
    dist.or / dist.ol [B,P] (object point -> nearest hand vertex), clamped to [0, field_max]."""
    from pytorch3d.ops import knn_points

    hm = {s: mano[s].hand_mean.detach().cpu().numpy() for s in mano}
    params = seq.mano_params(js, hands_mean=hm)
    V = {}
    for s in ("r", "l"):
        p = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in params[s].items()}
        V[s] = mano[s](global_orient=p["global_orient"], hand_pose=p["hand_pose"], betas=p["betas"],
                       transl=p["transl"]).vertices
    O = torch.as_tensor(seq.object_points(js), dtype=torch.float32, device=device)
    out = {}
    for s in ("r", "l"):
        d_ho = knn_points(V[s], O, K=1).dists.sqrt()[..., 0]
        d_oh = knn_points(O, V[s], K=1).dists.sqrt()[..., 0]
        out[f"dist.{s}o"] = d_ho.clamp(0, field_max)
        out[f"dist.o{s}"] = d_oh.clamp(0, field_max)
    out["mano.v3d.r"], out["mano.v3d.l"], out["object.v"] = V["r"], V["l"], O
    return out
