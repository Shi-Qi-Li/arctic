"""Where the hoi_gen sources live and where the prepared data goes."""
from __future__ import annotations

import glob
import os
import os.path as op

ART = os.environ.get("HOIGEN_ART", "/data/lishiqi/art")
HOIGEN_REPO = op.join(ART, "hoi_gen")  # for hoi_gen.io.mano / hoi_gen.assets.urdf
VIDEO_ROOT = op.join(ART, "hoi_gen_egocentric_minimax")  # generated 24 fps videos (480x480)
RENDER_ROOT = op.join(ART, "hoi_gen/_DATA/hoi_gen_egocentric")  # conditioning renders (30 fps, 512x512) + cameras
MOTION_ROOT = op.join(ART, "hoi_gen_motion_data")  # SMPL-X + object motion (30 fps)
MANO_ROOT = op.join(ART, "hoi_gen/_DATA/hoi_gen_motion_data_mano")  # MANO refit of the motion's hands
DATA_ROOT = op.join(ART, "hoi_gen/_DATA")  # object URDFs (aoc/ articraft/ artiverse/ physag3d/), catalog.jsonl

OUT_ROOT = os.environ.get("HOIGEN_OUT", "./data/hoigen_data")


def list_seqs() -> list[str]:
    """Sequence ids (= object instance dirs, e.g. 'aoc__laptop_010') that have a generated video."""
    return sorted(d for d in os.listdir(VIDEO_ROOT)
                  if not d.startswith(".") and glob.glob(op.join(VIDEO_ROOT, d, "*.mp4")))


def _one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one match for {pattern}, found {len(hits)}")
    return hits[0]


def seq_files(seq: str) -> dict:
    return {
        "video": _one(op.join(VIDEO_ROOT, seq, "*_ego.mp4")),
        "render": _one(op.join(RENDER_ROOT, seq, "*_ego.mp4")),
        "camera": _one(op.join(RENDER_ROOT, seq, "*_ego_camera.npz")),
        "motion": _one(op.join(MOTION_ROOT, seq, "*_motion.npz")),
        "mano": _one(op.join(MANO_ROOT, seq, "*_mano.npz")),
    }


def object_urdf(motion_urdf: str) -> str:
    """The motion stores the URDF as '/hoi_gen/_DATA/<source>/objects/<id>/model.urdf'; resolve it locally."""
    rel = motion_urdf.split("/_DATA/", 1)[1]
    return op.join(DATA_ROOT, rel)
