"""Object templates for InterField on arbitrary articulated (URDF) objects.

ARCTIC's InterField reads an object as a fixed template: 600 subsampled points of the object in its canonical pose
(the network input, centred) and up to 4000 mesh vertices (where the object->hand distances are predicted and
evaluated). hoi_gen objects are URDFs with any number of links, so each object gets the same two things from its
surface instead of from its mesh vertices (CAD vertices are far too uneven to use directly):

- n_dense points sampled on the link meshes by area (every link with geometry gets at least `min_per_link`), each
  kept in its own link's frame, so a frame's link poses place it: p_world = link_pose[link_idx] @ p_local;
- farthest point sampling of those in the canonical pose (zero joint values, URDF root frame) down to n_points,
  in FPS order, so the first n_sub points are themselves an even subsample (the 600-point network input).
"""
from __future__ import annotations

import numpy as np


def farthest_point_order(x: np.ndarray, k: int, start: int = 0) -> np.ndarray:
    """Indices of k points of x [N,3] chosen by farthest point sampling, in selection order."""
    n = len(x)
    k = min(k, n)
    idx = np.empty(k, np.int64)
    idx[0] = start
    d = np.linalg.norm(x - x[start], axis=1)
    for i in range(1, k):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(x - x[idx[i]], axis=1))
    return idx


def build_template(urdf: str, motion_link_names: list[str], n_points: int = 4000, n_sub: int = 600,
                   n_dense: int = 20000, min_per_link: int = 16, seed: int = 0) -> dict:
    import trimesh

    from hoi_gen.assets.urdf import load_object

    obj = load_object(urdf)
    names = [ln for ln in motion_link_names if ln in obj.link_meshes]
    missing = [ln for ln in obj.link_meshes if ln not in motion_link_names]
    if missing:
        raise ValueError(f"URDF links with geometry not in the motion: {missing}")
    areas = np.array([obj.link_meshes[ln].area for ln in names])
    alloc = np.maximum(min_per_link, np.round(n_dense * areas / areas.sum()).astype(int))
    rng = np.random.default_rng(seed)
    pts, lidx = [], []
    for ln, n in zip(names, alloc):
        m = obj.link_meshes[ln]
        p, _ = trimesh.sample.sample_surface(m, int(n), seed=int(rng.integers(1 << 31)))
        pts.append(np.asarray(p, np.float64))
        lidx.append(np.full(len(p), motion_link_names.index(ln)))
    local = np.concatenate(pts)
    link_idx = np.concatenate(lidx)

    # canonical pose: zero joint values (clipped to limits), URDF root at the origin
    fk = obj.fk(obj.zero_qpos()[None])
    T = np.stack([fk[ln][0] if ln in fk else np.eye(4) for ln in motion_link_names])  # [L,4,4]
    cano = np.einsum("nij,nj->ni", T[link_idx, :3, :3], local) + T[link_idx, :3, 3]
    order = farthest_point_order(cano, n_points, start=int(np.argmin(cano[:, 1])))
    local, link_idx, cano = local[order], link_idx[order], cano[order]
    center = cano.mean(0)
    ext = cano.max(0) - cano.min(0)
    sub = cano[:n_sub]
    diameter = float(np.max(np.linalg.norm(sub[:, None] - sub[None], axis=-1)))
    return {
        "pts_local": local.astype(np.float32),  # [P,3] in the point's link frame
        "link_idx": link_idx.astype(np.int16),  # [P] index into the motion's object_link_names
        "pts_cano": cano.astype(np.float32),  # [P,3] canonical pose, URDF root frame (not centred)
        "center": center.astype(np.float32),
        "extent": ext.astype(np.float32),
        "diameter": np.float32(diameter),
        "n_sub": np.int32(n_sub),
        "link_names": np.array(motion_link_names),
        "links_with_points": np.array(names),
        "movable_joints": np.array(obj.joint_names),
        "urdf": urdf,
    }


def pose_points(pts_local: np.ndarray, link_idx: np.ndarray, link_poses: np.ndarray) -> np.ndarray:
    """Template points in the world for link poses [..., L, 4, 4] -> [..., P, 3]."""
    T = link_poses[..., link_idx, :, :]
    return np.einsum("...pij,pj->...pi", T[..., :3, :3], pts_local) + T[..., :3, 3]
