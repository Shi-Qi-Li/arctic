"""Temporal alignment of a generated (MiniMax) egocentric video to its hoi_gen motion.

The generator was conditioned on the flat-shaded render of the motion (30 fps, 360 frames, 12 s) resampled to 24 fps
on the motion's own clock: video frame j shows motion time j / 24 s, i.e. motion frame 1.25 * j. It generates in
49-frame chunks, so 12 s (288 frames) was padded to 294; frames 288..293 lie past the end of the motion.

The generated video follows that clock only approximately: in some sequences it lags an event by up to ~1 s and then
catches up. `align_sequence` measures this. It compares every video frame with every render frame through ImageNet
ResNet-50 features (layer3, pooled to 7x7, with the per-video mean removed so the render-vs-photo appearance gap
cancels), then finds the monotonic path j -> render frame that best matches the frames while staying close to the
nominal slope (dynamic time warping with a slope prior and a band). Inside a static hold the similarity is flat and
the prior keeps the nominal clock; at a fast event (reach, release, articulation) the path snaps to it.
"""
from __future__ import annotations

import numpy as np

FPS_VIDEO = 24.0
FPS_MOTION = 30.0
NOMINAL_SLOPE = FPS_MOTION / FPS_VIDEO  # 1.25 motion frames per video frame

_NET = None


def _backbone(threads: int | None = None):
    global _NET
    import torch
    import torchvision

    if threads:
        torch.set_num_threads(threads)
    if _NET is None:
        net = torchvision.models.resnet50()
        # torchvision's official ImageNet weights (legacy .tar format, hence weights_only=False)
        net.load_state_dict(torch.load(
            __import__("os").path.expanduser("~/.cache/torch/hub/checkpoints/resnet50-19c8e357.pth"),
            weights_only=False))
        net.eval()
        _NET = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
    return _NET


def frame_features(frames_rgb: np.ndarray, batch: int = 48, threads: int | None = None) -> np.ndarray:
    """frames_rgb [N,H,W,3] uint8 RGB -> unit feature vectors [N, D], temporal mean removed."""
    import cv2
    import torch
    import torch.nn.functional as F

    net = _backbone(threads)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(frames_rgb), batch):
            x = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in frames_rgb[i:i + batch]])
            x = (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - mean) / std
            f = F.adaptive_avg_pool2d(net(x), 7)
            out.append(F.normalize(f, dim=1).flatten(1))
    feat = torch.cat(out)
    feat = feat - feat.mean(0, keepdim=True)
    return F.normalize(feat, dim=1).numpy()


def dtw_path(S: np.ndarray, slope: float = NOMINAL_SLOPE, band: int = 45, lam: float = 0.05,
             max_step: int = 3, end_slack: int = 6) -> np.ndarray:
    """Monotonic path through similarity S [nV, nR] (video rows, render columns), maximising similarity minus
    lam * (step - slope)^2 per video frame; |i - slope*j| <= band; starts at render frame <= end_slack and ends
    within end_slack of the end of the render (both ends of every motion are a rest pose). Returns i(j) [nV]."""
    nV, nR = S.shape
    INF = 1e18
    cost = -S
    D = np.full((nV, nR), INF)
    back = np.zeros((nV, nR), np.int8)
    cols = np.arange(nR)
    D[0, :end_slack + 1] = cost[0, :end_slack + 1]
    steps = np.arange(max_step + 1)
    pen = lam * (steps - slope) ** 2
    for j in range(1, nV):
        best = np.full(nR, INF)
        arg = np.zeros(nR, np.int8)
        for k in steps:
            prev = np.full(nR, INF)
            prev[k:] = D[j - 1, :nR - k] if k else D[j - 1]
            cand = prev + pen[k]
            m = cand < best
            best[m] = cand[m]
            arg[m] = k
        inband = np.abs(cols - slope * j) <= band
        D[j] = np.where(inband, best + cost[j], INF)
        back[j] = arg
    i = int(np.argmin(D[-1, nR - 1 - end_slack:])) + nR - 1 - end_slack
    path = np.zeros(nV, int)
    for j in range(nV - 1, -1, -1):
        path[j] = i
        i -= back[j, i]
    return path


def smooth_monotone(path: np.ndarray, win: int = 7) -> np.ndarray:
    """Moving average of an integer DTW path (removes the 1/2-frame staircase), kept non-decreasing."""
    pad = win // 2
    p = np.pad(path.astype(float), pad, mode="edge")
    s = np.convolve(p, np.ones(win) / win, mode="valid")
    return np.maximum.accumulate(s)


def align_sequence(video_rgb: np.ndarray, render_rgb: np.ndarray, n_keep: int, threads: int | None = None,
                   **dtw_kw) -> dict:
    """Align the first n_keep video frames to the render. Returns per-video-frame arrays (float motion frame
    indices on the 30 fps clock) and diagnostics."""
    fv = frame_features(video_rgb[:n_keep], threads=threads)
    fr = frame_features(render_rgb, threads=threads)
    S = fv @ fr.T
    nR = S.shape[1]
    j = np.arange(n_keep)
    nominal = np.clip(NOMINAL_SLOPE * j, 0, nR - 1)
    path = dtw_path(S, **dtw_kw)
    src = np.clip(smooth_monotone(path), 0, nR - 1)
    rows = np.arange(n_keep)
    s_path = S[rows, path]
    s_nom = S[rows, np.round(nominal).astype(int)]
    # how distinct the matched render frame is: its similarity against the row's spread
    z_path = (s_path - S.mean(1)) / (S.std(1) + 1e-6)
    return {
        "src_nominal": nominal.astype(np.float32),
        "src_dtw": src.astype(np.float32),
        "path_dtw": path.astype(np.int16),
        "drift": (src - nominal).astype(np.float32),  # motion frames; >0: video ahead of the nominal clock
        "sim_path": s_path.astype(np.float32),
        "sim_nominal": s_nom.astype(np.float32),
        "z_path": z_path.astype(np.float32),
        "sim": S.astype(np.float16),
    }
