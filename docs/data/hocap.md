# HO-Cap egocentric test set for InterField

[HO-Cap](https://irvlutd.github.io/HOCap/) (Wang et al. 2024) records hand-object interaction with 8 RealSense cameras
and a head-mounted HoloLens 2. Its HoloLens PV view is egocentric, real, and its 64 objects (YCB-like everyday items)
appear in neither ARCTIC nor hoi_gen, so it tests InterField on unseen objects and an unseen capture setup.

## What is used

| | |
|---|---|
| images | HoloLens PV colour frames, 1280x720, one per annotated frame (30 fps), every 3rd kept (10 fps) |
| hands | `poses_m.npy`: MANO per hand, manopth with 45 PCA components, per-subject betas (`calibration/mano/`) |
| objects | `poses_o.npy`: (x, y, z, w, t) per object and frame, meshes `models/<id>/cleaned_mesh_10000.obj` (metres) |
| camera | `poses_pv.npy`: HoloLens camera-to-world (OpenCV) per frame; intrinsics `calibration/intrinsics/hololens_*.yaml` |
| world | z up (table at z ~ 0, the HoloLens at ~0.43 m) |

64 sequences, 9 subjects. Many sequences annotate one hand only (`meta.yaml: mano_sides`); the other hand is skipped
in every metric. Each sequence has 4 objects on the table; a frame's InterField object (`target`) is the one nearest to
an annotated hand. `multi_object` marks frames where two hands each touch a different object (InterField models one).

## Build

```bash
# 1. annotations (already in /data/lishiqi/HO-Cap as zips), in HO-Cap's layout
mkdir -p data/hocap_data/raw && cd data/hocap_data/raw
for z in poses calibration models; do unzip -q -n /data/lishiqi/HO-Cap/$z.zip -d .; done; cd -
# 2. egocentric frames only: range requests into the public per-subject zips (8-22 GB each, ~1 GB of HoloLens frames)
~/miniconda3/envs/hoir/bin/python scripts_data/hocap_fetch_ego.py --stride 3 --threads 32
# 3. test set (arctic_env; HO-Cap's MANO from the manopth sources, ARCTIC's MANO model files)
~/miniconda3/envs/arctic_env/bin/python scripts_data/hocap_build_testset.py
```

`src/hoigen/remote_zip.py` reads single members of a remote zip (one HTTP range request each), so only the HoloLens
frames and `meta.yaml` are downloaded. HO-Cap's MANO is run exactly as its toolkit does (manopth `ManoLayer`,
`flat_hand_mean=False`, `ncomps=45`, `use_pca=True`, per-subject betas, output / 1000); the vertices are stored, not
converted to ARCTIC's MANO convention, so no shape-convention difference (smplx's left-hand `shapedirs`) can enter.

## Format

`data/hocap_data/test/seqs/<subject>__<seq>.npz`: `frame_idx`, `hand_present` [2], `verts_r/_l` [N,778,3] (world, m),
`joints2d_r/_l`, `joints3d_cam_r/_l`, `right_valid`, `left_valid`, `object_ids`, `obj_poses` [N,O,4,4], `obj_min_dist`
[N,O,2], `target`, `multi_object`, `is_valid`, `world_to_cam`, `K`, `img_hw`, `rest_rot` [O,3,3], `betas`, `image_dir`.
`data/hocap_data/test/objects/<id>.npz`: `pts_cano` [4000,3] (FPS on the mesh surface; the first 600 are the network
input), `diameter`, `extent`. Validity follows ARCTIC: `is_valid` = the target's centre in the image; `right_valid` =
annotated, wrist and >= 3 joints in the image.

## Evaluate

```bash
python scripts_method/hoigen_field.py eval --dataset hocap --hocap_hands both --hocap_subset all|contact|bimanual \
    --load_ckpt <ckpt> --template_frame rest|urdf --obj_upsampler knn|learned --out <json>
```

**The test set is the two-handed sequences** (`--hocap_hands both`, the default; `any` = all 64):

| frames | sequences | frames | |
|---|---|---|---|
| `all` | 21 | 7,758 | 52 objects, 8 subjects (subject_1 has none); target in view 91.7% |
| `contact` | 21 | 5,490 | a hand within 5 mm of the target object |
| `bimanual` | 21 | 965 | both hands within 5 mm of it |

In view: right hand 40.6% of frames, left 34.4%, both 10.9%. 61 frames have the two hands on different objects.

`src/hoigen/hocap_data.py` serves the frames like the hoi_gen dataset (image: the whole frame padded to a square and
resized to 224, as ARCTIC's egocentric frames). Metrics are ARCTIC's avg/ho, avg/oh (mm) over annotated hands, and
acc/ho, acc/oh at 10 fps over consecutive kept frames (`all` only).

What is comparable across models: avg/ho for every model (hand vertices have a fixed topology). avg/oh only for models
whose object upsampler works on new objects (the interpolated one); a learned 600->4000 layer maps to the vertex order
of the objects it was trained on.

## Results (two-handed sequences)

`logs/hocap_eval/<model>_<subset>.json`; per-sequence avg/ho in `logs/hocap_eval/per_seq_ho_all.json`. Frames: all
7,758, contact 5,490, bimanual 965. avg/* in mm, acc/* in m/s^2 at 10 fps, over runs of consecutive kept frames within
each subset.

| # | model | upsampler | templates | ho all | ho contact | ho bimanual | oh all | oh contact | oh bimanual | acc/ho all | acc/ho contact | acc/ho bimanual | acc/oh all | acc/oh contact | acc/oh bimanual |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | released ARCTIC egocentric `58e200d16` | learned | object frame | 24.01 | 21.06 | 14.60 | 30.49 | 32.23 | 38.71 | 0.56 | 0.47 | 0.37 | 0.85 | 0.73 | 0.55 |
| 1 | released ARCTIC egocentric `58e200d16` | learned | rest | 24.12 | 21.12 | 14.53 | 29.22 | 30.88 | 37.12 | 0.57 | 0.47 | 0.37 | 0.82 | 0.71 | 0.53 |
| – | hoi_gen pretrain only (epoch 20) | interpolated | rest | 24.45 | 24.96 | 21.95 | 22.02 | 25.14 | 30.92 | 0.92 | 0.83 | 0.70 | 0.82 | 0.81 | 0.70 |
| – | hoi_gen pretrain only (best, epoch 16) | interpolated | rest | 22.96 | 23.55 | 22.09 | 21.01 | 24.19 | 31.02 | 0.87 | 0.79 | 0.64 | 0.75 | 0.74 | 0.67 |
| – | hoi_gen pretrain only (epoch 20) | learned | rest | 26.11 | 25.93 | 16.35 | 29.42 | 30.65 | 30.09 | 0.75 | 0.65 | 0.55 | 0.58 | 0.51 | 0.35 |
| 2a | hoi_gen pretrain → ARCTIC fine-tune | interpolated | rest | 18.84 | 17.26 | 12.62 | 21.19 | 22.51 | 27.77 | 0.55 | 0.45 | 0.34 | 0.68 | 0.60 | 0.44 |
| 2b | hoi_gen pretrain → ARCTIC fine-tune | learned | rest | 22.72 | 19.56 | 12.07 | 26.02 | 27.11 | 33.61 | 0.54 | 0.44 | 0.33 | 0.71 | 0.62 | 0.47 |
| 3 | ARCTIC egocentric → hoi_gen fine-tune, upsampler trainable | learned | object frame | 31.81 | 26.72 | 23.49 | 29.28 | 27.90 | 31.16 | 1.10 | 0.98 | 0.59 | 0.94 | 0.70 | 0.41 |
| 3 | ARCTIC egocentric → hoi_gen fine-tune, upsampler frozen | learned | object frame | 27.09 | 21.73 | 22.69 | 27.23 | 25.95 | 30.82 | 0.81 | 0.69 | 0.57 | 0.73 | 0.55 | 0.40 |
| ref | best constant distance for every object point (100 / 92 / 45 mm) | – | – | – | – | – | 24.88 | 30.18 | 29.30 | – | – | – | – | – | – |

- avg/ho: 2a vs 1 per sequence (all frames): better on 20/21 sequences (sign test p < 1e-4), median -4.9 mm; 2b vs 1:
  15/21 (p = 0.08), median -2.4 mm. One trained model per row.
- avg/oh: a learned 600->4000 upsampler maps to the vertex order of its training objects, so on new objects it is
  close to the best constant guess (above it on all frames for every learned model; on contact frames 2b and the
  item-3 models are 2-4 mm below it; on bimanual frames all learned models are above it). The interpolated models are
  3-4 mm below it on all frames and 5-8 mm on contact frames; on bimanual frames only 2a is below it (by 1.5 mm), the
  interpolated pretrain-only models are ~1.7 mm above it.
- acc/oh: a near-constant object field is perfectly smooth, so a low acc/oh does not by itself mean a good object field.
