"""Ground truth of a hoi_gen motion on the frames of its generated video.

Motion quantities live on the 30 fps clock (frames 0..359). A video frame j is assigned a fractional motion frame
src[j] (from `align`); everything is interpolated there: rotations by slerp between the two neighbouring motion frames
(MANO joint rotations, object link rotations, camera rotation), translations linearly.

Conventions (same as the hoi_gen exports):
- world: hoi_gen's, y up, metres;
- MANO: v1.2, use_pca=False, betas 0, *absolute* hand pose (flat_hand_mean=True). ARCTIC's layers use
  flat_hand_mean=False: to feed these poses to them, subtract the layer's hands_mean from hand_pose;
- joints: 21 in OpenPose order (hoi_gen.io.mano_warpper.MANO);
- camera: world_to_cam in OpenCV convention (x right, y down, z forward); K for the 480x480 video (the 512x512
  render's K scaled by 480/512: the video is the render resized, not cropped).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _ab(src: np.ndarray, n: int):
    src = np.clip(np.asarray(src, np.float64), 0, n - 1)
    a = np.floor(src).astype(int)
    b = np.minimum(a + 1, n - 1)
    return a, b, src - a


def lerp(x: np.ndarray, src: np.ndarray) -> np.ndarray:
    a, b, w = _ab(src, len(x))
    w = w.reshape((-1,) + (1,) * (x.ndim - 1))
    return x[a] * (1 - w) + x[b] * w


def slerp_rotvec(aa: np.ndarray, src: np.ndarray) -> np.ndarray:
    """aa [T, ..., 3] axis-angle -> [N, ..., 3] at fractional frames src."""
    a, b, w = _ab(src, len(aa))
    shp = aa.shape[1:-1]
    ra = Rotation.from_rotvec(aa[a].reshape(-1, 3))
    rb = Rotation.from_rotvec(aa[b].reshape(-1, 3))
    ww = np.repeat(w, int(np.prod(shp)) if shp else 1)[:, None]
    r = ra * Rotation.from_rotvec((ra.inv() * rb).as_rotvec() * ww)
    return r.as_rotvec().reshape((len(src),) + shp + (3,))


def slerp_rigid(T: np.ndarray, src: np.ndarray) -> np.ndarray:
    """T [T, ..., 4, 4] rigid transforms -> [N, ..., 4, 4]: slerp of the rotation, lerp of the translation."""
    a, b, w = _ab(src, len(T))
    shp = T.shape[1:-2]
    m = int(np.prod(shp)) if shp else 1
    ra = Rotation.from_matrix(T[a, ..., :3, :3].reshape(-1, 3, 3))
    rb = Rotation.from_matrix(T[b, ..., :3, :3].reshape(-1, 3, 3))
    ww = np.repeat(w, m)[:, None]
    R = (ra * Rotation.from_rotvec((ra.inv() * rb).as_rotvec() * ww)).as_matrix()
    out = np.zeros((len(src),) + shp + (4, 4))
    out[..., :3, :3] = R.reshape((len(src),) + shp + (3, 3))
    out[..., :3, 3] = lerp(T[..., :3, 3], src)
    out[..., 3, 3] = 1
    return out


def interp_camera(world_to_cam: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Interpolate the camera pose (cam_to_world: centre lerp, rotation slerp) and return world_to_cam."""
    c2w = np.linalg.inv(world_to_cam)
    return np.linalg.inv(slerp_rigid(c2w, src))


def project(X_world: np.ndarray, world_to_cam: np.ndarray, K: np.ndarray):
    """X [N, P, 3], world_to_cam [N, 4, 4], K [3, 3] -> (uv [N, P, 2], X_cam [N, P, 3])."""
    Xc = np.einsum("nij,npj->npi", world_to_cam[:, :3, :3], X_world) + world_to_cam[:, None, :3, 3]
    z = np.maximum(Xc[..., 2:3], 1e-6)
    uv = np.einsum("ij,npj->npi", K[:2, :3], np.concatenate([Xc[..., :2] / z, np.ones_like(z)], -1))
    return uv, Xc


def in_image(uv: np.ndarray, X_cam: np.ndarray, width: int, height: int) -> np.ndarray:
    return (uv[..., 0] >= 0) & (uv[..., 0] <= width - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1) \
        & (X_cam[..., 2] > 0)


def hand_valid(uv: np.ndarray, X_cam: np.ndarray, width: int, height: int) -> np.ndarray:
    """ARCTIC's rule: the root (wrist, joint 0) and at least 3 joints inside the image."""
    ins = in_image(uv, X_cam, width, height)
    return ins[:, 0] & (ins.sum(1) >= 3)


def mano_world(layers: dict, params: dict, side: str):
    """MANO vertices [N,778,3] and joints [N,21,3] in the world from hoi_gen MANO params."""
    from hoi_gen.io.mano import mano_forward

    out = mano_forward(layers[side], params[f"{side}_global_orient"], params[f"{side}_hand_pose"],
                       params[f"{side}_transl"], params.get(f"{side}_betas"))
    return out.vertices.detach().numpy(), out.joints.detach().numpy()


def min_dists(hand_v: np.ndarray, obj_p: np.ndarray) -> np.ndarray:
    """Per frame, the smallest hand-vertex to object-point distance (m)."""
    from scipy.spatial import cKDTree

    return np.array([cKDTree(o).query(h, k=1)[0].min() for h, o in zip(hand_v, obj_p)], np.float32)
