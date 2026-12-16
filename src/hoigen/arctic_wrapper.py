"""ARCTIC's InterField-SF wrapper for models trained on hoi_gen data (scripts_method/hoigen_field.py).

Same data, processing, loss, metrics and checkpoint format as `field_sf`, so ARCTIC's extract_predicts.py and
evaluate_metrics.py run unchanged. Methods:
  field_sf_knn      object distances at ARCTIC's mesh vertices interpolated from the heads' 600 outputs over each
                    ARCTIC object's own template (inverse distance, 3 nearest of its 600 `v_sub` points, canonical pose)
  field_sf_learned  ARCTIC's learned 600->4000 layer (identical to `field_sf` with --template_frame canonical)
`--template_frame rest` turns every sample's object template into the hoi_gen 'rest' convention (the object's first-
frame orientation, ARCTIC's world re-axed to hoi_gen's up and camera facing; scripts_data/hoigen_arctic_rest_rot.py),
as for models trained with `--template_frame rest`.
"""
from __future__ import annotations

import os.path as op

import numpy as np
import torch

from common.xdict import xdict
from src.callbacks.process.process_field import process_data
from src.hoigen import paths
from src.hoigen.field_data import interp_weights
from src.hoigen.field_model import FieldSFHoiGen
from src.models.field_sf.wrapper import FieldSFWrapper

NUM_V_O = 4000  # FieldSF.num_v_o: ARCTIC's object vertices are padded to this


class HoiGenArcticWrapper(FieldSFWrapper):
    obj_upsampler = "knn"

    def __init__(self, args):
        super().__init__(args)
        self.model = FieldSFHoiGen("resnet50", args.focal_length, args.img_res, obj_upsampler=self.obj_upsampler)
        ot = self.model.arti_head.object_tensors.obj_tensors
        self.obj_names = list(ot["names"])
        idx_tab = np.zeros((len(self.obj_names), NUM_V_O, 3), np.int64)
        w_tab = np.zeros((len(self.obj_names), NUM_V_O, 3), np.float32)
        for i in range(len(self.obj_names)):
            n = int(ot["v_len"][i])
            idx, w = interp_weights(ot["v_sub"][i].cpu().numpy(), ot["v"][i, :n].cpu().numpy())
            idx_tab[i, :n], w_tab[i, :n] = idx, w  # padded vertices: weight 0
        # not persistent: ARCTIC-format checkpoints keep loading with strict=True
        self.register_buffer("knn_idx_tab", torch.from_numpy(idx_tab), persistent=False)
        self.register_buffer("knn_w_tab", torch.from_numpy(w_tab), persistent=False)
        self.template_frame = getattr(args, "template_frame", "canonical")
        self.rest_rot = None
        if self.template_frame == "rest":
            # training reads <setup>_train, validation/extraction <setup>_val: load both (sequence names are unique)
            self.rest_rot = {}
            for split in (f"{args.setup}_train", f"{args.setup}_val"):
                rot_p = op.join(paths.OUT_ROOT, f"arctic_rest_rot_{split}.npy")
                assert op.exists(rot_p), f"{rot_p} missing: run scripts_data/hoigen_arctic_rest_rot.py --split {split}"
                self.rest_rot.update(np.load(rot_p, allow_pickle=True).item())
        self.process_fn = self._process

    def _adapt(self, meta_info):
        oi = torch.tensor([self.obj_names.index(q) for q in meta_info["query_names"]], device=self.knn_idx_tab.device)
        meta_info["knn_idx"] = self.knn_idx_tab[oi]
        meta_info["knn_w"] = self.knn_w_tab[oi]
        if self.rest_rot is not None:
            seqs = ["/".join(p.split("/")[-4:-2]) for p in meta_info["imgname"]]
            R = torch.as_tensor(np.stack([self.rest_rot[s] for s in seqs]), device=meta_info["v0.o"].device)
            v0_o = torch.einsum("bij,bpj->bpi", R, meta_info["v0.o"])  # centred, so stays centred
            meta_info.overwrite("v0.o", v0_o)  # xdict refuses plain re-assignment

    def _process(self, models, inputs, targets, meta_info, mode, args):
        inputs, targets, meta_info = process_data(models, inputs, targets, meta_info, mode, args)
        self._adapt(meta_info)
        return inputs, targets, meta_info

    def inference(self, inputs, meta_info):
        raise NotImplementedError("submission inference does not build the per-sample hoi_gen templates")


class FieldSFKNNWrapper(HoiGenArcticWrapper):
    obj_upsampler = "knn"


class FieldSFLearnedWrapper(HoiGenArcticWrapper):
    obj_upsampler = "learned"
