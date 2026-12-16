"""Visualise hoi_gen training samples exactly as InterField sees them, to check the training data.

For random training frames (`--split`), one row each:
  1. the network input: the augmented 224x224 crop from HoiGenFieldDataset (train=True);
  2. the ground-truth distance fields of that sample (field_model.field_targets) drawn on the original 480x480 frame
     and pushed through the same crop/augmentation: hands as MANO meshes, the object as its 4000 template points
     (ARCTIC's plasma map: bright = contact, dark = >= 10 cm);
  3. the same, seen from the side (no image), to see where on the object the contact is;
  4. the object template the network gets (its first 600 canonical points; moving parts in colour, base in grey).
The crop is also redone without the overlay and compared with the network input pixel for pixel.

  CUDA_VISIBLE_DEVICES=1 python scripts_method/hoigen_vis_train.py --n 8
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as op
import sys

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path = ["."] + sys.path
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import pyrender  # noqa: E402
import trimesh  # noqa: E402

import common.data_utils as data_utils  # noqa: E402
from common.body_models import build_mano_aa  # noqa: E402
from src.hoigen import paths  # noqa: E402
from src.hoigen.field_data import HoiGenFieldDataset  # noqa: E402
from src.hoigen.field_model import field_targets  # noqa: E402
from src.hoigen.keypoints import frame_error  # noqa: E402

INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
MOVING, BASE = "#2a78d6", "#b5b4ae"
CMAP = matplotlib.colormaps["plasma"]
CV2GL = np.diag([1.0, -1.0, -1.0])  # OpenCV camera -> OpenGL camera


def dist_colors(d):
    return CMAP(1 - np.clip(d, 0, 0.1) / 0.1)


def render(verts_cam: dict, faces: dict, obj_cam, colors: dict, K, size, side=False, point_size=3.0):
    """Hands (meshes) and object (points) in OpenCV camera coordinates -> RGB [size,size,3] and mask."""
    scene = pyrender.Scene(ambient_light=(0.55, 0.55, 0.55), bg_color=(1, 1, 1, 0))
    pts = {"obj": obj_cam, **verts_cam}
    if side:  # rotate about the object's centre, then move back to see it whole
        c = obj_cam.mean(0)
        R = trimesh.transformations.rotation_matrix(np.radians(60), [0, 1, 0])[:3, :3]
        ext = np.ptp(np.concatenate(list(pts.values())), 0).max()
        pts = {k: (v - c) @ R.T + c + np.array([0, 0, 0.6 * ext]) for k, v in pts.items()}
    for s, v in pts.items():
        if s == "obj":
            scene.add(pyrender.Mesh.from_points(v @ CV2GL, colors=colors["obj"]))
        else:
            m = trimesh.Trimesh(v @ CV2GL, faces[s], vertex_colors=colors[s], process=False)
            scene.add(pyrender.Mesh.from_trimesh(m))
    scene.add(pyrender.IntrinsicsCamera(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], znear=0.01, zfar=10))
    for pos in ([0, -1, 1], [0, 1, 1], [1, 1, 2]):
        pose = np.eye(4)
        pose[:3, 3] = pos
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.0), pose=pose)
    r = pyrender.OffscreenRenderer(size, size, point_size=point_size)
    color, depth = r.render(scene, flags=pyrender.RenderFlags.RGBA)
    r.delete()
    mask = depth > 0
    color = np.where(mask[..., None], color[..., :3], 255).astype(np.float32)  # white background
    return color, mask


def zoom(img, mask, margin=0.15):
    """Square crop around the rendered content."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return img
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    h = max(ys.max() - ys.min(), xs.max() - xs.min()) * (1 + 2 * margin) / 2 + 4
    y0, y1 = int(max(cy - h, 0)), int(min(cy + h, img.shape[0]))
    x0, x1 = int(max(cx - h, 0)), int(min(cx + h, img.shape[1]))
    return cv2.resize(img[y0:y1, x0:x1], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)


def crop_like_input(img480, meta_b, H, W):
    augm = {"rot": float(meta_b["aug_rot"]), "sc": 1.0, "pn": np.asarray(meta_b["aug_pn"]), "flip": 0}
    out = data_utils.rgb_processing(True, img480.astype(np.float32), [W / 2.0, H / 2.0], max(H, W) / 200.0, augm, 224)
    return np.transpose(out, (1, 2, 0))


def pick(split, n, seed):
    """n random training frames, at least ~3/4 with a hand within 5 mm of the object, one per sequence."""
    rng = np.random.default_rng(seed)
    seqs = list(split["seqs"])
    rng.shuffle(seqs)
    want_contact = int(round(n * 0.75))
    picks = []
    for s in seqs:
        d = np.load(op.join(paths.OUT_ROOT, "seqs", f"{s}.npz"))
        js = np.array(split["frames"][s])
        cont = js[np.minimum(d["min_dist_r"][js], d["min_dist_l"][js]) < 0.005]
        need_contact = sum(p[2] for p in picks) < want_contact
        pool = cont if need_contact and len(cont) else js
        picks.append((s, int(rng.choice(pool)), bool(need_contact and len(cont))))
        if len(picks) == n:
            return picks
    return picks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="inst_train")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="logs/hoigen_train_vis")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    split = json.load(open(op.join(paths.OUT_ROOT, "splits", f"{a.split}.json")))
    picks = pick(split, a.n, a.seed)
    tmp = op.join(a.out, "picked_split.json")
    json.dump({"seqs": [s for s, _, _ in picks], "frames": {s: [j] for s, j, _ in picks}}, open(tmp, "w"))

    mano = {s: build_mano_aa(is_rhand=(s == "r")) for s in ("r", "l")}
    hands_mean = {s: mano[s].hand_mean.numpy() for s in mano}
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    ds = HoiGenFieldDataset(tmp, train=True, hands_mean=hands_mean, workers=4)
    rows, report = [], []
    for i in range(len(ds)):
        inputs, targets, meta = ds[i]
        seq, j = meta["seq"], meta["j"]
        tg = {k: torch.as_tensor(np.asarray(v))[None] for k, v in targets.items()}
        gt = field_targets(tg, mano["r"], mano["l"])
        V = {}
        with torch.no_grad():
            for s in ("r", "l"):
                V[s] = mano[s](global_orient=tg[f"mano.go.{s}"], hand_pose=tg[f"mano.hp.{s}"],
                               betas=torch.zeros(1, 10), transl=tg[f"mano.transl.{s}"]).vertices[0].numpy()
        obj = np.asarray(targets["object.v"])
        sd = np.load(op.join(paths.OUT_ROOT, "seqs", f"{seq}.npz"))
        o = np.load(op.join(paths.OUT_ROOT, "objects", f"{seq}.npz"))
        k = int(np.where(sd["frame_idx"] == j)[0][0])
        w2c, K = sd["world_to_cam"][k].astype(np.float64), sd["K"].astype(np.float64)
        H, W = (int(x) for x in sd["img_hw"])
        cam = lambda X: X @ w2c[:3, :3].T + w2c[:3, 3]  # noqa: E731
        colors = {"r": dist_colors(gt["dist.ro"][0].numpy()), "l": dist_colors(gt["dist.lo"][0].numpy()),
                  "obj": dist_colors(torch.minimum(gt["dist.or"], gt["dist.ol"])[0].numpy())}
        faces = {s: np.asarray(mano[s].faces) for s in ("r", "l")}
        Vc = {s: cam(V[s]) for s in V if sd[{"r": "right_valid", "l": "left_valid"}[s]][k]}
        rgb, mask = render(Vc, faces, cam(obj), colors, K, H, point_size=5.0)

        raw = cv2.cvtColor(cv2.imread(op.join(paths.OUT_ROOT, "images", seq, f"{j:05d}.jpg")), cv2.COLOR_BGR2RGB)
        net_in = data_utils.denormalize_images(inputs["img"][None])[0].permute(1, 2, 0).numpy()
        redo = crop_like_input(raw, meta, H, W)
        same = float(np.abs(redo - net_in).max())
        comp = np.where(mask[..., None], rgb, raw.astype(np.float32))
        overlay = crop_like_input(comp, meta, H, W)
        side_rgb, side_mask = render({s: cam(V[s]) for s in V}, faces, cam(obj), colors, K, H, side=True,
                                     point_size=4.0)
        side_rgb = zoom(side_rgb, side_mask)

        # template, coloured by whether its link moves relative to the base during the sequence
        lp = sd["obj_link_poses"]
        rel = np.linalg.inv(lp[:, :1]) @ lp
        moving_link = np.ptp(rel[:, :, :3, :], axis=0).max((1, 2)) > 1e-3
        n_sub = int(o["n_sub"])
        tmpl, mov = np.asarray(meta["v0.o"]), moving_link[o["link_idx"][:n_sub].astype(int)]

        kp = np.load(op.join(paths.OUT_ROOT, "kp", f"{seq}.npz"))["kp"][j:j + 1]
        with np.errstate(all="ignore"):
            kp_err = float(frame_error(kp, sd["joints2d_r"][k:k + 1], sd["joints2d_l"][k:k + 1])[0])
        info = {"seq": seq, "type": str(sd["object_type"]), "j": j, "motion_frame": round(float(sd["src"][k]), 1),
                "drift": round(float(sd["drift"][k]), 1), "aug_rot_deg": round(float(meta["aug_rot"]), 1),
                "min_dist_r_mm": round(float(gt["dist.ro"].min()) * 1000, 1),
                "min_dist_l_mm": round(float(gt["dist.lo"].min()) * 1000, 1),
                "kp_err_px": None if np.isnan(kp_err) else round(kp_err, 1), "phase": str(sd["phase"][k]),
                "input_reproduced_max_abs_diff": round(same, 6)}
        report.append(info)
        print(json.dumps(info), flush=True)
        rows.append((net_in, overlay, side_rgb / 255.0, tmpl, mov, info))

    cols = ["network input (augmented)", "ground truth on the input", "ground truth, side view",
            "object template (network input)"]
    fig = plt.figure(figsize=(4 * len(cols), 4.1 * len(rows)), facecolor=SURFACE)
    for r, (net_in, overlay, side, tmpl, mov, info) in enumerate(rows):
        for c, img in enumerate((net_in, overlay / 255.0 if overlay.max() > 1.5 else overlay, side)):
            ax = fig.add_subplot(len(rows), len(cols), r * len(cols) + c + 1)
            ax.imshow(np.clip(img, 0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=11, color=INK)
            if c == 0:
                ax.set_ylabel(f"{info['type']}\n{info['seq'][:34]}\nframe {info['j']}", fontsize=8, color=INK2)
            if c == 1:
                ax.text(0.02, 0.02, f"min dist R {info['min_dist_r_mm']} / L {info['min_dist_l_mm']} mm\n"
                        f"keypoint err {info['kp_err_px']} px, rot {info['aug_rot_deg']}°",
                        fontsize=7.5, color="white", transform=ax.transAxes,
                        bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1.5))
        ax = fig.add_subplot(len(rows), len(cols), r * len(cols) + 4, projection="3d")
        ax.scatter(*tmpl[~mov].T[[0, 2, 1]], s=2, c=BASE, depthshade=False, label="base")
        ax.scatter(*tmpl[mov].T[[0, 2, 1]], s=3, c=MOVING, depthshade=False, label="moving parts")
        ax.set_box_aspect(np.ptp(tmpl[:, [0, 2, 1]], 0) + 1e-3)
        ax.view_init(elev=20, azim=-60)
        ax.set_axis_off()
        if r == 0:
            ax.set_title(cols[3], fontsize=11, color=INK)
            ax.legend(frameon=False, fontsize=8, loc="lower left")
    sm = matplotlib.cm.ScalarMappable(cmap=matplotlib.colormaps["plasma_r"], norm=matplotlib.colors.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=fig.axes, orientation="horizontal", fraction=0.012, pad=0.01, aspect=60)
    cb.set_label("ground-truth distance to the other surface (mm): bright = contact, dark = ≥ 100 mm", color=INK2)
    fig.savefig(op.join(a.out, "train_examples.png"), dpi=85, facecolor=SURFACE, bbox_inches="tight")
    json.dump(report, open(op.join(a.out, "train_examples.json"), "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
