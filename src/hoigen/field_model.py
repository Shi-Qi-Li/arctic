"""InterField-SF on arbitrary objects (hoi_gen), initialised from an ARCTIC checkpoint.

Same network as src.models.field_sf (ResNet-50 image feature, PointNet over the hand and object templates, four
distance heads, learned 195->778 hand upsamplers). One change: the object's 600->4000 upsampling. ARCTIC's is a
learned linear layer over the vertex order of its 11 object meshes, meaningless for other objects; here the 4000
distances are interpolated from the 600 template points by inverse distance over the 3 nearest (per object, from the
dataset). `upsampling_o` stays in the module so ARCTIC checkpoints load unchanged, unused.
"""
from __future__ import annotations

import numpy as np
import torch

from common.xdict import xdict
from src.models.field_sf.model import FieldSF


class FieldSFHoiGen(FieldSF):
    def __init__(self, backbone, focal_length, img_res, obj_upsampler: str = "knn"):
        """obj_upsampler: 'knn' (interpolate over the object's own template) or 'learned' (ARCTIC's 600->4000 layer,
        output k = the object's k-th point: for hoi_gen objects, the k-th of the 4000 FPS-ordered points)."""
        super().__init__(backbone, focal_length, img_res)
        assert obj_upsampler in ("knn", "learned"), obj_upsampler
        self.obj_upsampler = obj_upsampler

    def forward(self, inputs, meta_info):
        images = inputs["img"]
        points_r = meta_info["v0.r"].permute(0, 2, 1)[:, :, 21:]
        points_l = meta_info["v0.l"].permute(0, 2, 1)[:, :, 21:]
        points_o = meta_info["v0.o"].permute(0, 2, 1)
        points_all = torch.cat((points_r, points_l, points_o), dim=2)

        img_feat = self.backbone(images)
        img_feat = self.avgpool(img_feat).view(img_feat.shape[0], -1)
        img_feat = self.down(img_feat)

        self.num_mano_pts = points_r.shape[2]
        self.num_object_pts = points_o.shape[2]
        img_feat_all = img_feat[:, :, None].repeat(1, 1, self.num_mano_pts * 2 + self.num_object_pts)
        pts_all_feat = torch.cat((points_all, img_feat_all), dim=1)
        dist_ro, dist_lo, dist_or, dist_ol = self._decode(pts_all_feat)

        out = xdict()
        out["dist.ro"] = self.upsampling_r(dist_ro[:, :, None])[:, :, 0]
        out["dist.lo"] = self.upsampling_l(dist_lo[:, :, None])[:, :, 0]
        for key, d in (("dist.or", dist_or), ("dist.ol", dist_ol)):
            if self.obj_upsampler == "learned":
                out[key] = self.upsampling_o(d[:, :, None])[:, :, 0]
            else:
                idx, w = meta_info["knn_idx"], meta_info["knn_w"]  # [B,P,k]
                out[key] = (torch.gather(d, 1, idx.flatten(1)).view_as(w) * w).sum(-1)
        return out


def load_arctic_ckpt(model: FieldSF, ckpt_p: str) -> dict:
    sd = torch.load(ckpt_p, map_location="cpu")["state_dict"]
    sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    res = model.load_state_dict(sd, strict=True)
    return {"loaded": len(sd), "missing": res.missing_keys, "unexpected": res.unexpected_keys}


class HandTemplates:
    """MANO T-pose templates (21 joints + 195 decimated vertices, root-centred), as process_generic builds them."""

    def __init__(self, mano_r, mano_l, device):
        from common.body_models import MANODecimator
        from src.callbacks.process.process_generic import prepare_mano_template

        sampler = MANODecimator()
        with torch.no_grad():
            self.r = prepare_mano_template(1, mano_r, sampler, is_right=True)[0].to(device)
            self.l = prepare_mano_template(1, mano_l, sampler, is_right=False)[0].to(device)

    def __call__(self, batch_size):
        return self.r.expand(batch_size, -1, -1), self.l.expand(batch_size, -1, -1)


@torch.no_grad()
def field_targets(targets: dict, mano_r, mano_l, max_dist: float = 0.1) -> dict:
    """Hand vertices (stored ones, `verts.r`/`verts.l`, or from MANO parameters), then the four nearest-neighbour
    distance fields clamped to [0, max_dist] (as src.callbacks.process.process_generic.prepare_interfield)."""
    from pytorch3d.ops import knn_points

    B = targets["object.v"].shape[0]
    V = {}
    for s, layer in (("r", mano_r), ("l", mano_l)):
        if f"verts.{s}" in targets:
            V[s] = targets[f"verts.{s}"].float()
            continue
        V[s] = layer(global_orient=targets[f"mano.go.{s}"], hand_pose=targets[f"mano.hp.{s}"],
                     betas=torch.zeros(B, 10, device=targets["object.v"].device),
                     transl=targets[f"mano.transl.{s}"]).vertices
    O = targets["object.v"]
    out = {}
    for s in ("r", "l"):
        out[f"dist.{s}o"] = knn_points(V[s], O, K=1).dists[..., 0].sqrt().clamp(0, max_dist)
        out[f"dist.o{s}"] = knn_points(O, V[s], K=1).dists[..., 0].sqrt().clamp(0, max_dist)
    return out


def frame_metrics(pred: dict, gt: dict, is_valid: torch.Tensor, present: dict | None = None) -> dict:
    """ARCTIC's avg/ho and avg/oh per frame (mm): mean |gt - pred| over the hand (object) vertices, averaged over the
    hands; NaN where the frame is not valid. present {'r','l'}: [B] masks of annotated hands (default: both)."""
    def err(k):
        return (gt[k] - pred[k].float()).abs().mean(1)

    ones = torch.ones_like(is_valid, dtype=torch.float32)
    pr = (present or {}).get("r", ones).float()
    pl = (present or {}).get("l", ones).float()
    cnt = (pr + pl).clamp(min=1e-9)
    ho = (err("dist.ro") * pr + err("dist.lo") * pl) / cnt * 1000
    oh = (err("dist.or") * pr + err("dist.ol") * pl) / cnt * 1000
    nan = torch.full_like(ho, float("nan"))
    v = is_valid > 0
    return {"avg/ho": torch.where(v, ho, nan), "avg/oh": torch.where(v, oh, nan)}


def accel_error(gt: np.ndarray, pred: np.ndarray, valid: np.ndarray, fps: float) -> np.ndarray:
    """ARCTIC's acceleration error of a distance field over consecutive frames ([N, V] each), m/s^2, per frame
    (NaN at the ends and where any of t-1, t, t+1 is invalid)."""
    h = 1.0 / fps
    a_gt = (gt[:-2] - 2 * gt[1:-1] + gt[2:]) / h ** 2
    a_pr = (pred[:-2] - 2 * pred[1:-1] + pred[2:]) / h ** 2
    e = np.abs(a_pr - a_gt).mean(1)
    ok = np.convolve(valid.astype(float), np.ones(3), mode="valid") == 3
    e[~ok] = np.nan
    return np.concatenate([[np.nan], e, [np.nan]])
