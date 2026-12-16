"""Compare InterField-SF checkpoints on ARCTIC's egocentric val set (P2): where do fine-tuned models break?

Runs every checkpoint on the same frames through ARCTIC's own data processing, then writes to --out:
  calibration.png   mean predicted distance and mean error per ground-truth distance bin (hand->object, object->hand)
  per_object.png    avg/ho and avg/oh per ARCTIC object
  examples.png      contact frames rendered with the distance fields (ARCTIC's plasma map: bright = contact,
                    dark = >= 10 cm): ground truth and each model, overlaid on the input and from the side
  frames.json       per-frame errors

  CUDA_VISIBLE_DEVICES=1 python scripts_method/hoigen_vis_compare.py --stride 12
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as op
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

sys.path = ["."] + sys.path

MODELS = {  # name -> (checkpoint, colour: reference categorical slots 1-3)
    "ARCTIC 58e200d16 (provided)": ("logs/58e200d16/checkpoints/last.ckpt", "#2a78d6"),
    "fine-tuned, upsampler trainable": ("logs/hoigen_ft_origup_58e200d16/checkpoints/last.ckpt", "#eb6834"),
    "fine-tuned, upsampler frozen": ("logs/hoigen_ft_origup_frozen_58e200d16/checkpoints/last.ckpt", "#1baf7a"),
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FIELD_MAX = 0.1
BINS = np.arange(0, 0.1001, 0.005)  # 5 mm bins below the 10 cm cap; the cap itself is its own bin


def build(args_cli):
    sys.argv = ["x", "--method", "field_sf", "--setup", "p2", "--load_ckpt", MODELS[next(iter(MODELS))][0],
                "--num_workers", "16"]
    from src.parsers.parser import construct_args

    args = construct_args()
    args.experiment = None
    import src.factory as factory

    wrappers = {}
    for name, (ckpt, _) in MODELS.items():
        w = factory.fetch_model(args).cuda()
        w.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
        w.eval()
        w.model.arti_head.object_tensors.to("cuda")
        wrappers[name] = w
    from src.datasets.arctic_dataset import ArcticDataset

    ds = ArcticDataset(args=args, split="val")
    return args, wrappers, ds


def to_cuda(d):
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in d.items()}


@torch.no_grad()
def run(wrappers, batch):
    inputs, targets, meta = (to_cuda(x) for x in batch)
    return {name: w.forward(inputs, targets, meta, "vis") for name, w in wrappers.items()}


def frame_errors(vis):
    """Per frame: avg/ho, avg/oh (mm, ARCTIC's definition), and the closest GT hand-object distance."""
    vlen = vis["targets.object.v_len"]
    out = []
    for b in range(len(vlen)):
        n = int(vlen[b])
        ho = np.mean([float((vis[f"pred.dist.{k}"][b] - vis[f"targets.dist.{k}"][b]).abs().mean()) for k in ("ro", "lo")])
        oh = np.mean([float((vis[f"pred.dist.{k}"][b, :n] - vis[f"targets.dist.{k}"][b, :n]).abs().mean())
                      for k in ("or", "ol")])
        gmin = min(float(vis["targets.dist.ro"][b].min()), float(vis["targets.dist.lo"][b].min()))
        out.append({"ho": ho * 1000, "oh": oh * 1000, "gt_min": gmin * 1000})
    return out


class Calib:
    """Sums of predicted distance and |error| per GT-distance bin."""

    def __init__(self):
        self.s = {k: np.zeros((len(BINS), 3)) for k in ("ho", "oh")}  # per bin: count, sum pred, sum |err|

    def add(self, kind, gt, pred):
        gt, pred = gt.flatten().cpu().numpy(), pred.flatten().float().cpu().numpy()
        b = np.where(gt >= FIELD_MAX - 1e-6, len(BINS) - 1, np.minimum(np.digitize(gt, BINS) - 1, len(BINS) - 2))
        for col, val in ((0, np.ones_like(gt)), (1, pred), (2, np.abs(pred - gt))):
            self.s[kind][:, col] += np.bincount(b, weights=val, minlength=len(BINS))


def plot_calibration(calibs, out_p):
    centers = np.append((BINS[:-1] + 0.0025) * 1000, 100.0)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True, facecolor=SURFACE)
    titles = {"ho": "hand vertex → object", "oh": "object vertex → hand"}
    for c, kind in enumerate(("ho", "oh")):
        for name, cal in calibs.items():
            s = cal.s[kind]
            ok = s[:, 0] > 0
            color = MODELS[name][1]
            axs[0, c].plot(centers[ok], s[ok, 1] / s[ok, 0] * 1000, color=color, lw=2, marker="o", ms=4, label=name)
            axs[1, c].plot(centers[ok], s[ok, 2] / s[ok, 0] * 1000, color=color, lw=2, marker="o", ms=4, label=name)
        axs[0, c].plot([0, 100], [0, 100], color=INK2, lw=1, ls="--", label="perfect")
        axs[0, c].set_title(titles[kind], color=INK, fontsize=12, loc="left")
        axs[0, c].set_ylabel("mean predicted distance (mm)", color=INK2)
        axs[1, c].set_ylabel("mean |error| (mm)", color=INK2)
        axs[1, c].set_xlabel("ground-truth distance (mm); 100 = capped (≥ 10 cm)", color=INK2)
        cnt = calibs[next(iter(calibs))].s[kind][:, 0]
        frac_cap = cnt[-1] / cnt.sum()
        axs[1, c].text(0.02, 0.95, f"{frac_cap:.0%} of vertices are at the 10 cm cap", transform=axs[1, c].transAxes,
                       color=INK2, fontsize=9, va="top")
    for ax in axs.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=INK2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlim(-2, 104)
    axs[0, 0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("ARCTIC P2 val: predicted vs true distance", color=INK, fontsize=14, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_p, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_per_object(frames, out_p):
    objs = sorted({f["object"] for f in frames})
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=SURFACE)
    names = list(MODELS)
    h = 0.8 / len(names)
    y = np.arange(len(objs))
    for c, kind in enumerate(("ho", "oh")):
        ax = axs[c]
        for i, name in enumerate(names):
            vals = [np.nanmean([f[name][kind] for f in frames if f["object"] == o and f["valid"]]) for o in objs]
            ax.barh(y + (i - 1) * h, vals, height=h * 0.9, color=MODELS[name][1], label=name)
        ax.set_yticks(y, objs)
        ax.invert_yaxis()
        ax.set_xlabel(f"avg/{kind} (mm)", color=INK2)
        ax.set_title({"ho": "hand → object", "oh": "object → hand"}[kind], color=INK, loc="left")
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.tick_params(colors=INK2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[1].legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    fig.suptitle("ARCTIC P2 val: error per object", color=INK, fontsize=14, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_p, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def as_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def render_panel(w, vis, b, fields, sideview):
    """Both hands and the object, coloured by distance; the object by the distance to the nearer hand."""
    from common.data_utils import denormalize_images
    from common.mesh import Mesh
    from src.callbacks.vis.visualize_field import dist2vc_hands, render_meshes

    n, nf = int(vis["targets.object.v_len"][b]), int(vis["targets.object.f_len"][b])
    img = denormalize_images(vis["inputs.img"][b:b + 1])[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)
    K = as_np(vis["meta_info.intrinsics"][b])
    meshes, names = [], []
    for s in ("r", "l"):
        if vis[f"targets.{dict(r='right', l='left')[s]}_valid"][b] > 0:
            meshes.append(Mesh(v=as_np(vis[f"targets.mano.v3d.cam.{s}"][b]),
                               f=as_np(vis[f"meta_info.mano.faces.{s}"]),
                               vc=dist2vc_hands(fields[f"dist.{s}o"][b].float().cpu(), FIELD_MAX)))
            names.append(s)
    d_obj = torch.minimum(fields["dist.or"][b, :n], fields["dist.ol"][b, :n]).float().cpu()
    meshes.append(Mesh(v=as_np(vis["targets.object.v.cam"][b, :n]), f=as_np(vis["targets.object.f"][b, :nf]),
                       vc=dist2vc_hands(d_obj, FIELD_MAX)))
    names.append("object")
    return render_meshes(w.renderer, meshes, names, K, None if sideview else img,
                         sideview_angle=45 if sideview else None)


def plot_examples(wrappers, vis_all, picks, frames, out_p):
    from common.data_utils import denormalize_images

    names = list(MODELS)
    w0 = wrappers[names[0]]
    cols = ["input"] + ["ground truth"] + names
    n = len(picks)
    fig, axs = plt.subplots(2 * n, len(cols), figsize=(3.0 * len(cols), 3.0 * 2 * n), facecolor=SURFACE)
    for r, (b, fi) in enumerate(picks):
        f = frames[fi]
        gt = {k: vis_all[names[0]][f"targets.{k}"] for k in ("dist.ro", "dist.lo", "dist.or", "dist.ol")}
        panels = [("input", None), ("ground truth", gt)] + [
            (nm, {k: vis_all[nm][f"pred.{k}"] for k in ("dist.ro", "dist.lo", "dist.or", "dist.ol")}) for nm in names]
        for c, (title, fields) in enumerate(panels):
            for v, side in enumerate((False, True)):
                ax = axs[2 * r + v, c]
                if fields is None:
                    im = denormalize_images(vis_all[names[0]]["inputs.img"][b:b + 1])[0].permute(1, 2, 0)
                    ax.imshow(im.cpu().numpy().clip(0, 1) if not side else np.ones((224, 224, 3)) * 0.99)
                    if side:
                        ax.text(0.5, 0.5, f"{f['object']}\n{f['seq']}\nframe {f['frame']}", ha="center",
                                va="center", fontsize=9, color=INK2, transform=ax.transAxes)
                else:
                    ax.imshow(render_panel(w0, vis_all[names[0]], b, fields, side))
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0 and v == 0:
                    ax.set_title(title, fontsize=10, color=INK)
                if v == 0 and title in MODELS:
                    ax.text(0.02, 0.02, f"ho {f[title]['ho']:.1f}  oh {f[title]['oh']:.1f} mm", fontsize=8,
                            color="white", transform=ax.transAxes,
                            bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1.5))
    sm = matplotlib.cm.ScalarMappable(cmap=matplotlib.cm.get_cmap("plasma_r"),
                                      norm=matplotlib.colors.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axs, orientation="horizontal", fraction=0.012, pad=0.01, aspect=60)
    cb.set_label("distance to the other surface (mm): bright = contact, dark = ≥ 100 mm", color=INK2)
    fig.savefig(out_p, dpi=90, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stride", type=int, default=12, help="every n-th val frame")
    p.add_argument("--n_examples", type=int, default=6)
    p.add_argument("--out", default="logs/hoigen_compare_arctic")
    cli = p.parse_args()
    os.makedirs(cli.out, exist_ok=True)
    args, wrappers, ds = build(cli)
    idx = list(range(0, len(ds), cli.stride))
    loader = DataLoader(Subset(ds, idx), batch_size=32, shuffle=False, num_workers=16)
    calibs = {name: Calib() for name in MODELS}
    frames = []
    for batch in loader:
        vis = run(wrappers, batch)
        v0 = vis[next(iter(MODELS))]
        errs = {name: frame_errors(v) for name, v in vis.items()}
        valid = v0["targets.is_valid"].cpu().numpy() > 0
        for b, imgname in enumerate(v0["meta_info.imgname"]):
            sid, seq, _, fr = imgname.split("/")[-4:]
            frames.append({"img": imgname, "seq": f"{sid}/{seq}", "frame": fr[:-4], "object": seq.split("_")[0],
                           "valid": bool(valid[b]), "gt_min": errs[next(iter(MODELS))][b]["gt_min"],
                           **{name: {"ho": errs[name][b]["ho"], "oh": errs[name][b]["oh"]} for name in MODELS}})
        for name, v in vis.items():
            m = torch.as_tensor(valid, device=v["targets.dist.ro"].device)
            for k in ("ro", "lo"):
                calibs[name].add("ho", v[f"targets.dist.{k}"][m], v[f"pred.dist.{k}"][m])
            vlen = v["targets.object.v_len"]
            for b in np.where(valid)[0]:
                n = int(vlen[b])
                for k in ("or", "ol"):
                    calibs[name].add("oh", v[f"targets.dist.{k}"][b, :n], v[f"pred.dist.{k}"][b, :n])
        print(f"{len(frames)}/{len(idx)} frames", flush=True)

    json.dump(frames, open(op.join(cli.out, "frames.json"), "w"))
    for name in MODELS:
        ok = [f for f in frames if f["valid"]]
        print(f"{name}: avg/ho {np.mean([f[name]['ho'] for f in ok]):.2f}  avg/oh {np.mean([f[name]['oh'] for f in ok]):.2f}"
              f"  ({len(ok)} frames)")
    plot_calibration(calibs, op.join(cli.out, "calibration.png"))
    plot_per_object(frames, op.join(cli.out, "per_object.png"))

    # examples: contact frames (a hand within 5 mm), one per object, at evenly spaced error levels of the frozen run
    key = list(MODELS)[-1]
    cand = sorted([i for i, f in enumerate(frames) if f["valid"] and f["gt_min"] < 5], key=lambda i: frames[i][key]["oh"])
    picks, seen = [], set()
    for q in np.linspace(0.1, 0.97, cli.n_examples * 3):
        i = cand[int(q * (len(cand) - 1))]
        if frames[i]["object"] not in seen:
            picks.append(i)
            seen.add(frames[i]["object"])
        if len(picks) == cli.n_examples:
            break
    picks = sorted(picks, key=lambda i: frames[i][key]["oh"])
    batch = next(iter(DataLoader(Subset(ds, [idx[i] for i in picks]), batch_size=len(picks), shuffle=False)))
    vis_all = run(wrappers, batch)
    plot_examples(wrappers, vis_all, list(enumerate(picks)), frames, op.join(cli.out, "examples.png"))
    print("wrote", cli.out)


if __name__ == "__main__":
    main()
