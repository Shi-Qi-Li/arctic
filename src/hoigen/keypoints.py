"""2D hand keypoints detected in the generated video (MediaPipe HandLandmarker), to check and refine the alignment.

MediaPipe's 21 landmarks are in OpenPose order, like the stored MANO joints (joints2d_r / joints2d_l). Its
Left/Right labels assume a mirrored selfie view and are unreliable on these egocentric frames, so detections are
matched to the ground-truth hands by distance, not by label.

MediaPipe 0.10 needs protobuf < 5; run this stage with an environment that has it (see docs/data/hoigen.md).
"""
from __future__ import annotations

import os

import numpy as np

TASK = os.environ.get("HOIGEN_HAND_TASK",
                      "/data/lishiqi/hoi/thirdparty/HACO_RELEASE/data/base_data/demo_data/hand_landmarker.task")
_DET = None


def detector():
    global _DET
    if _DET is None:
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        _DET = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=TASK), running_mode=vision.RunningMode.IMAGE,
            num_hands=2, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
    return _DET


def detect_frames(frames_rgb: np.ndarray) -> dict:
    """frames [N,H,W,3] RGB -> kp [N,2,21,2] pixels (NaN where no hand), score [N,2] (handedness confidence)."""
    import mediapipe as mp

    n, h, w = frames_rgb.shape[:3]
    kp = np.full((n, 2, 21, 2), np.nan, np.float32)
    score = np.zeros((n, 2), np.float32)
    det = detector()
    for j in range(n):
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frames_rgb[j])))
        for k, (lm, hd) in enumerate(zip(r.hand_landmarks[:2], r.handedness[:2])):
            kp[j, k] = [[p.x * w, p.y * h] for p in lm]
            score[j, k] = hd[0].score
    return {"kp": kp, "score": score}


def frame_error(det_kp: np.ndarray, gt_r: np.ndarray, gt_l: np.ndarray) -> np.ndarray:
    """Mean 2D keypoint error (px) of each frame's detections to the nearer ground-truth hand, averaged over the
    frame's detections. det_kp [N,2,21,2] (NaN = none), gt_* [N,21,2]. NaN where nothing was detected."""
    e_r = np.linalg.norm(det_kp - gt_r[:, None], axis=-1).mean(-1)  # [N,2]
    e_l = np.linalg.norm(det_kp - gt_l[:, None], axis=-1).mean(-1)
    e = np.fmin(e_r, e_l)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.where(np.isnan(e), np.nan, e), axis=1)
