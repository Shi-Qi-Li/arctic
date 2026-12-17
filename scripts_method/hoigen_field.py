"""Fine-tune / evaluate InterField-SF on the hoi_gen egocentric data (docs/data/hoigen.md).

  # fine-tune the ARCTIC P2 (egocentric) InterField-SF checkpoint for 10 epochs on the inst protocol
  python scripts_method/hoigen_field.py train --load_ckpt logs/58e200d16/checkpoints/last.ckpt --epochs 10 \
      --exp_dir logs/hoigen_ft
  # evaluate a checkpoint on a split (the ARCTIC checkpoint itself gives the zero-shot baseline)
  python scripts_method/hoigen_field.py eval --load_ckpt logs/hoigen_ft/checkpoints/last.ckpt --split test

Loss, optimiser and defaults follow ARCTIC's InterField-SF egocentric setup (Adam, lr 1e-5, batch 64, gradient
clipping 150, distances clamped at 10 cm, src/callbacks/loss/loss_field.py); metrics are ARCTIC's avg/ho, avg/oh (mm)
and acc/ho, acc/oh (m/s^2, here at the video's 24 fps), averaged over frames.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as op
import sys
import time

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

sys.path = ["."] + sys.path
from common.body_models import build_mano_aa  # noqa: E402
from common.xdict import xdict  # noqa: E402
from src.callbacks.loss.loss_field import dist_loss  # noqa: E402
from src.hoigen import paths  # noqa: E402
from src.hoigen.field_data import HoiGenFieldDataset  # noqa: E402
from src.hoigen.field_model import (FieldSFHoiGen, HandTemplates, accel_error, field_targets,  # noqa: E402
                                    frame_metrics, load_arctic_ckpt)


def to_dev(d: dict, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in d.items()}


class Runner:
    def __init__(self, args):
        self.args = args
        self.dev = torch.device("cuda")
        self.mano_r = build_mano_aa(is_rhand=True).to(self.dev)
        self.mano_l = build_mano_aa(is_rhand=False).to(self.dev)
        self.hands_mean = {"r": self.mano_r.hand_mean.cpu().numpy(), "l": self.mano_l.hand_mean.cpu().numpy()}
        self.templates = HandTemplates(self.mano_r, self.mano_l, self.dev)
        self.model = FieldSFHoiGen("resnet50", focal_length=1000.0, img_res=224,
                                   obj_upsampler=args.obj_upsampler).to(self.dev)
        if args.load_ckpt:
            logger.info(f"load {args.load_ckpt}: {load_arctic_ckpt(self.model, args.load_ckpt)}")
        self.amp = torch.bfloat16 if args.amp == "bf16" else None

    def split_file(self, split):
        return op.join(paths.OUT_ROOT, self.args.split_dir, f"{self.args.protocol}_{split}.json")

    def loader(self, split, train):
        if self.args.dataset == "hocap":
            assert not train, "HO-Cap is a test set"
            from src.hoigen.hocap_data import HoCapFieldDataset

            ds = HoCapFieldDataset(template_frame=self.args.template_frame, subset=self.args.hocap_subset,
                                   hands=self.args.hocap_hands, max_seqs=self.args.max_seqs)
            logger.info(f"HO-Cap ({self.args.hocap_hands}-hand sequences, {self.args.hocap_subset} frames): "
                        f"{len(ds.seqs)} seqs, {len(ds)} frames")
        else:
            ds = HoiGenFieldDataset(self.split_file(split), train=train, hands_mean=self.hands_mean,
                                    max_seqs=self.args.max_seqs, template_frame=self.args.template_frame)
            logger.info(f"{split}: {len(ds.seqs)} seqs, {len(ds)} frames")
        return DataLoader(ds, batch_size=self.args.batch_size if train else self.args.test_batch_size,
                          shuffle=train, num_workers=self.args.num_workers, pin_memory=True, drop_last=train,
                          persistent_workers=train and self.args.num_workers > 0)

    def step(self, batch, train):
        inputs, targets, meta = (to_dev(x, self.dev) for x in batch)
        B = inputs["img"].shape[0]
        meta["v0.r"], meta["v0.l"] = self.templates(B)
        gt = field_targets(targets, self.mano_r, self.mano_l, self.args.max_dist)
        gt["is_valid"] = targets["is_valid"]
        with torch.autocast("cuda", dtype=self.amp, enabled=self.amp is not None):
            pred = self.model(inputs, meta)
        pred = {k: v.float() for k, v in pred.items()}
        meta_l = {"mask": torch.ones_like(gt["dist.or"])}
        loss_dict = dist_loss(xdict(), pred, gt, meta_l)
        loss = sum(v * w for v, w in loss_dict.values())
        return loss, {k: (v * w).item() for k, (v, w) in loss_dict.items()}, pred, gt, targets, meta

    # ------------------------------------------------------------------ train
    def train(self):
        a = self.args
        os.makedirs(op.join(a.exp_dir, "checkpoints"), exist_ok=True)
        logger.add(op.join(a.exp_dir, "train.log"))
        json.dump(vars(a), open(op.join(a.exp_dir, "args.json"), "w"), indent=2)
        train_loader = self.loader("train", True)
        val_loader = self.loader("val", False)
        frozen = ("arti_head.",) + tuple(f"{m}." for m in a.freeze)
        for n, p in self.model.named_parameters():
            p.requires_grad_(not n.startswith(frozen))
        params = [p for p in self.model.parameters() if p.requires_grad]
        logger.info(f"frozen: {list(a.freeze)}; trainable tensors {len(params)}, "
                    f"parameters {sum(p.numel() for p in params) / 1e6:.2f}M")
        opt = torch.optim.Adam(params, lr=a.lr)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, a.lr_dec_epoch, gamma=a.lr_decay)
        hist = open(op.join(a.exp_dir, "metrics.jsonl"), "a")
        if a.val_first:
            v = self.evaluate(val_loader, max_batches=a.val_batches)
            logger.info(f"epoch 0 (before fine-tuning) val: {v}")
            hist.write(json.dumps({"epoch": 0, **v}) + "\n")
            hist.flush()
        it = 0
        best = float("inf")
        for epoch in range(1, a.epochs + 1):
            self.model.train()
            t0, run = time.time(), {}
            for bi, batch in enumerate(train_loader):
                loss, parts, *_ = self.step(batch, True)
                (loss / a.acc_grad).backward()
                if (bi + 1) % a.acc_grad == 0:
                    torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                it += 1
                for k, v in {"loss": loss.item(), **parts}.items():
                    run[k] = run.get(k, 0.0) + v
                if (bi + 1) % a.log_every == 0:
                    el = time.time() - t0
                    msg = " ".join(f"{k}={v / a.log_every:.4f}" for k, v in run.items())
                    logger.info(f"ep {epoch} it {bi + 1}/{len(train_loader)} {msg} | {(bi + 1) / el:.2f} it/s "
                                f"eta {(len(train_loader) - bi - 1) / ((bi + 1) / el) / 60:.0f} min")
                    hist.write(json.dumps({"epoch": epoch, "it": bi + 1, "global_it": it,
                                           **{k: v / a.log_every for k, v in run.items()}}) + "\n")
                    hist.flush()
                    run = {}
            sched.step()
            v = self.evaluate(val_loader, max_batches=a.val_batches)
            logger.info(f"epoch {epoch} val: {v} ({(time.time() - t0) / 60:.1f} min)")
            hist.write(json.dumps({"epoch": epoch, **v}) + "\n")
            hist.flush()
            # ARCTIC's checkpoint layout (model.*, mano_r.*, mano_l.*): its scripts load it with strict=True
            state = {f"model.{k}": t for k, t in self.model.state_dict().items()}
            state.update({f"mano_r.{k}": t for k, t in self.mano_r.state_dict().items()})
            state.update({f"mano_l.{k}": t for k, t in self.mano_l.state_dict().items()})
            sd = {"state_dict": state, "epoch": epoch, "obj_upsampler": a.obj_upsampler,
                  "val": v}
            if epoch % a.save_every == 0 or epoch == a.epochs:
                torch.save(sd, op.join(a.exp_dir, "checkpoints", f"epoch_{epoch:02d}.ckpt"))
            if v["loss"] < best:
                best = v["loss"]
                torch.save(sd, op.join(a.exp_dir, "checkpoints", "best.ckpt"))
                logger.info(f"new best val loss {best:.4f} at epoch {epoch}")
            torch.save(sd, op.join(a.exp_dir, "checkpoints", "last.ckpt"))

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self, loader, max_batches=0, per_seq_acc=False, fps=24.0):
        self.model.eval()
        losses, ho, oh = [], [], []
        acc = {"acc/ho": [], "acc/oh": []}
        buf = {}  # seq_idx -> lists of per-frame arrays (for the acceleration metrics)
        frame_step = getattr(loader.dataset, "frame_step", 1)

        def flush(si):
            b = buf.pop(si)
            cat = {k: np.concatenate(v) for k, v in b.items()}
            order = np.argsort(cat["j"])
            cat = {k: v[order] for k, v in cat.items()}
            step = np.diff(cat["j"])
            if len(step) < 2 or step.min() <= 0:
                return
            # acceleration over each run of consecutive frames (consecutive = the dataset's sampling step: 1 for
            # hoi_gen, 3 for HO-Cap at 10 fps); a subset of frames (e.g. contact only) breaks into several runs
            runs = np.split(np.arange(len(cat["j"])), np.where(step != frame_step)[0] + 1)
            for run in runs:
                if len(run) < 3:
                    continue
                c = {k: v[run] for k, v in cat.items()}
                iv = c["is_valid"] > 0
                pr, pl = c["present.r"] > 0, c["present.l"] > 0
                a_ro = accel_error(c["gt.dist.ro"], c["pred.dist.ro"], iv & pr & (c["right_valid"] > 0), fps)
                a_lo = accel_error(c["gt.dist.lo"], c["pred.dist.lo"], iv & pl & (c["left_valid"] > 0), fps)
                a_or = accel_error(c["gt.dist.or"], c["pred.dist.or"], iv & pr, fps)
                a_ol = accel_error(c["gt.dist.ol"], c["pred.dist.ol"], iv & pl, fps)
                with np.errstate(all="ignore"):
                    acc["acc/ho"].append(np.nanmean(np.stack([a_ro, a_lo]), 0))
                    acc["acc/oh"].append(np.nanmean(np.stack([a_or, a_ol]), 0))

        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            loss, _, pred, gt, targets, meta = self.step(batch, False)
            losses.append(loss.item())
            present = {s: targets[f"present.{s}"] for s in ("r", "l") if f"present.{s}" in targets}
            m = frame_metrics(pred, gt, targets["is_valid"], present or None)
            ho.append(m["avg/ho"].cpu().numpy())
            oh.append(m["avg/oh"].cpu().numpy())
            if per_seq_acc:
                sidx = meta["seq_idx"].cpu().numpy()
                for si in np.unique(sidx):
                    sel = sidx == si
                    b = buf.setdefault(int(si), {})
                    items = {"j": meta["j"].cpu().numpy()[sel], "is_valid": targets["is_valid"].cpu().numpy()[sel],
                             "right_valid": targets["right_valid"].cpu().numpy()[sel],
                             "left_valid": targets["left_valid"].cpu().numpy()[sel]}
                    for s_ in ("r", "l"):  # annotated hands (HO-Cap); hoi_gen always has both
                        pk = f"present.{s_}"
                        items[pk] = (targets[pk] if pk in targets else torch.ones_like(targets["is_valid"])
                                     ).cpu().numpy()[sel]
                    for k in ("dist.ro", "dist.lo", "dist.or", "dist.ol"):
                        items[f"gt.{k}"] = gt[k][torch.as_tensor(sel, device=self.dev)].cpu().numpy()
                        items[f"pred.{k}"] = pred[k][torch.as_tensor(sel, device=self.dev)].cpu().numpy()
                    for k, v in items.items():
                        b.setdefault(k, []).append(v)
                for si in [s for s in buf if s < sidx.min()]:  # the loader is ordered by sequence
                    flush(si)
        for si in list(buf):
            flush(si)
        out = {"loss": float(np.mean(losses)), "avg/ho": float(np.nanmean(np.concatenate(ho))),
               "avg/oh": float(np.nanmean(np.concatenate(oh))), "frames": int(sum(len(x) for x in ho))}
        if per_seq_acc and acc["acc/ho"]:
            with np.errstate(all="ignore"):
                out.update({k: float(np.nanmean(np.concatenate(v))) for k, v in acc.items()})
        self.model.train()
        return out

    def eval_split(self):
        a = self.args
        loader = self.loader(a.split, False)
        fps = a.acc_fps or (10.0 if a.dataset == "hocap" else 24.0)
        res = self.evaluate(loader, per_seq_acc=True, fps=fps)
        res.update({"ckpt": a.load_ckpt, "dataset": a.dataset, "template_frame": a.template_frame,
                    "obj_upsampler": a.obj_upsampler, "acc_fps": fps})
        res.update({"hocap_subset": a.hocap_subset, "hocap_hands": a.hocap_hands} if a.dataset == "hocap"
                   else {"protocol": a.protocol, "split": a.split})
        logger.info(f"{'HO-Cap ' + a.hocap_subset if a.dataset == 'hocap' else a.protocol + '_' + a.split}: {res}")
        if a.out:
            os.makedirs(op.dirname(a.out) or ".", exist_ok=True)
            json.dump(res, open(a.out, "w"), indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("--load_ckpt", default="logs/58e200d16/checkpoints/last.ckpt")
    p.add_argument("--protocol", default="inst", choices=["inst", "cat"])
    p.add_argument("--exp_dir", default="logs/hoigen_ft")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--acc_grad", type=int, default=1)
    p.add_argument("--test_batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr_dec_epoch", type=int, nargs="*", default=[])
    p.add_argument("--lr_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=150.0)
    p.add_argument("--max_dist", type=float, default=0.10)
    p.add_argument("--dataset", choices=["hoigen", "hocap"], default="hoigen", help="eval: test data")
    p.add_argument("--hocap_subset", choices=["all", "contact", "bimanual"], default="all",
                   help="HO-Cap frames: all, a hand within 5 mm of the target object, or both hands within 5 mm")
    p.add_argument("--hocap_hands", choices=["both", "any"], default="both",
                   help="HO-Cap sequences: only those annotating both hands (default), or all")
    p.add_argument("--acc_fps", type=float, default=0, help="frame rate for acc/* (default: 24 hoi_gen, 10 HO-Cap)")
    p.add_argument("--split_dir", default="splits", help="folder under the data root holding <protocol>_<split>.json")
    p.add_argument("--template_frame", choices=["urdf", "rest"], default="urdf",
                   help="object template orientation: URDF root frame, or its resting orientation in the world")
    p.add_argument("--save_every", type=int, default=1, help="keep epoch_XX.ckpt every N epochs (plus last, best)")
    p.add_argument("--freeze", nargs="*", default=[],
                   help="model submodules kept at their loaded weights, e.g. upsampling_o")
    p.add_argument("--obj_upsampler", choices=["knn", "learned"], default="knn",
                   help="object 600->4000 upsampling: interpolation over the object's template, or ARCTIC's layer")
    p.add_argument("--amp", choices=["bf16", "none"], default="bf16")
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_batches", type=int, default=0, help="limit validation batches (0 = all)")
    p.add_argument("--val_first", action="store_true", help="validate the loaded checkpoint before training")
    p.add_argument("--max_seqs", type=int, default=0, help="debug: use the first N sequences of each split")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    r = Runner(args)
    r.train() if args.mode == "train" else r.eval_split()


if __name__ == "__main__":
    main()
