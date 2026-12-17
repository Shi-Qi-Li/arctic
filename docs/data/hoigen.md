# hoi_gen egocentric (MiniMax) data for InterField

Photorealistic egocentric videos generated (MiniMax-H3, video-to-video) from flat-shaded renders of hoi_gen motions,
prepared as per-frame InterField ground truth.

| source | what | rate / size |
|---|---|---|
| `art/hoi_gen_egocentric_minimax/<seq>/*_ego.mp4` | generated video | 24 fps, 294 frames (12.25 s), 480x480 |
| `art/hoi_gen/_DATA/hoi_gen_egocentric/<seq>/*_ego.mp4` | the render it was conditioned on | 30 fps, 360 frames (12 s), 512x512 |
| `art/hoi_gen/_DATA/hoi_gen_egocentric/<seq>/*_ego_camera.npz` | ego camera per frame (K, world_to_cam) | 30 fps |
| `art/hoi_gen_motion_data/<seq>/*_motion.npz` | SMPL-X body + object (link poses, joint values, phases) | 30 fps |
| `art/hoi_gen/_DATA/hoi_gen_motion_data_mano/<seq>/*_mano.npz` | MANO refit of both hands | 30 fps |

4325 sequences, one object instance each (159 object types, 42 families in `catalog.jsonl`).

## How the video lines up with the motion

**Time.** Frame `j` of the 24 fps video shows motion frame `1.25 j` (the motion's own clock, starting at 0):
the generator resampled the 12 s render to 24 fps (288 frames) and, generating in 49-frame chunks, padded it to
294 = 6 x 49. Frames 288-293 lie past the end of the motion and are dropped. Starting the padding at the front
(motion frame `1.25 (j - 6)`) or stretching 360 frames over 294 both fit the video worse.

**The generated video follows that clock only approximately.** It often lags an event (a reach, a release, the
start of an articulation) and catches up later. In a random sample of 64 sequences the largest lag is typically
~20 motion frames (0.7 s), a quarter of the sequences exceed 40 frames (1.3 s), and ~27% of all frames are more than
15 motion frames (0.5 s) off the nominal clock: with the fixed `1.25 j` mapping these frames would get the wrong hand
pose (e.g. the hand still on the table while the video already holds the lid).
`src/hoigen/align.py` re-times every video frame: it compares each generated frame with each render frame
(ImageNet ResNet-50 layer-3 features pooled to 7x7, mean over the video removed so the render-vs-photo look cancels)
and takes the monotonic path that matches best while staying near slope 1.25 (dynamic time warping with a slope
prior, a +-3 s band, both ends pinned to the rest pose). Inside a hold the similarity is flat and the prior keeps the
nominal clock; at a fast event the path snaps to it. Both clocks are stored (`src_dtw`, `src_nominal`).

Checked against hands detected in the generated frames (MediaPipe, 64 random sequences, 18k frames with a detection;
mean 2D joint error to the projected ground truth, px at 480x480):

| clock | median | < 15 px | > 50 px | where the clocks differ by > 15 motion frames: median |
|---|---|---|---|---|
| nominal `1.25 j` | 11.2 | 61% | 11.1% | 28.1 |
| DTW (features) | 7.3 | 85% | 3.0% | 8.6 |
| best motion frame per video frame (oracle) | 6.5 | 89% | 1.5% | 7.3 |

Adding the keypoints to the DTW cost gains < 1 point on held-out frames, so the clock stays feature-only and the
keypoints serve as the per-frame check (`kp` stage, split builder).

**Space.** The video is the render resized from 512 to 480 (not cropped): `K_480 = K_512 * 480/512` (fx, fy, cx, cy).
The camera is OpenCV (`world_to_cam`, z forward). Projected MANO joints land on the generated hands.

**Ends of the sequences.** ARCTIC drops the first and last 10 frames of every sequence because its captured images
can be entirely black there (`src/arctic/split.py: glob_fnames`), and shifts image indices by a per-subject
`ioi_offset` (1-2 frames, `meta/misc.json`) to sync the cameras with the mocap. Neither applies here: the generated
videos have no black or broken frames at the ends or at the 49-frame chunk joins (frame-to-frame change is flat
there), the video and the motion start together, and both ends of every motion are a rest pose. Only the padding
(frames 288-293) is dropped; `--trim_start/--trim_end` in the split builder remove more if wanted.

## Pipeline

Environment: `hoir` (torch, torchvision, opencv, smplx, trimesh, yourdfpy; hoi_gen's URDF/MANO loaders are imported
from `art/hoi_gen`). CPU only.

```bash
P=~/miniconda3/envs/hoir/bin/python
$P scripts_data/hoigen_prepare.py --stage align   --workers 32 --threads 3  # ~1.5 h on 96 cores: render<->video similarity
$P scripts_data/hoigen_prepare.py --stage objects --workers 16 --threads 1  # ~6 min: object templates
$P scripts_data/hoigen_prepare.py --stage seqs    --workers 32 --threads 2  # ~5 min: per-frame ground truth
$P scripts_data/hoigen_prepare.py --stage images  --workers 32 --threads 1  # frames as JPEG q90 (~8.6 MB / sequence)
$MP scripts_data/hoigen_prepare.py --stage kp     --workers 32 --threads 1  # ~40 min: MediaPipe hand keypoints
$P scripts_data/hoigen_build_splits.py                                      # quality check + splits
```

The `kp` stage needs MediaPipe with protobuf < 5 (`hoir` has protobuf 7, which breaks MediaPipe 0.10); a venv on top
of `hoir` with only protobuf pinned works without touching `hoir`:

```bash
~/miniconda3/envs/hoir/bin/python -m venv --system-site-packages ~/venvs/hoir_mp
~/venvs/hoir_mp/bin/pip install "protobuf==4.25.5"
MP=~/venvs/hoir_mp/bin/python
```

The hand landmarker model is `hand_landmarker.task` (path in `src/hoigen/keypoints.py`, or `HOIGEN_HAND_TASK`).

Each stage skips sequences already done (`--overwrite` to redo); logs in `data/hoigen_data/log_<stage>.txt`.
Output root: `./data/hoigen_data` (`HOIGEN_OUT` to change).

## Format

`objects/<seq>.npz`: object template (the URDF's collision meshes, sampled by area, then farthest point sampling):

| key | shape | |
|---|---|---|
| `pts_local` | [4000, 3] | each point in its link's frame |
| `link_idx` | [4000] | index into the motion's `object_link_names` |
| `pts_cano` | [4000, 3] | canonical pose (zero joint values, URDF root frame) |
| `n_sub` | 600 | the first 600 points (FPS order) are an even subsample: InterField's object input |
| `diameter`, `extent`, `center` | | of the canonical points |

A frame's object points: `p_world = obj_link_poses[j, link_idx] @ pts_local`.

`seqs/<seq>.npz`: one row per kept video frame `j` (288 per sequence). World frame: hoi_gen's (y up, metres).

| key | shape | |
|---|---|---|
| `frame_idx` | [N] | video frame j (image `images/<seq>/<j:05d>.jpg`) |
| `src` | [N] | motion frame (30 fps, fractional) the ground truth is taken at (= `src_dtw`) |
| `src_nominal`, `src_dtw`, `drift` | [N] | the two clocks; `drift = src_dtw - src_nominal` |
| `align_sim`, `align_z`, `align_sim_nominal` | [N] | feature similarity of frame j to the render frame it is aligned to |
| `mano_{right,left}_{global_orient,hand_pose,transl}` | [N,3], [N,45], [N,3] | MANO, axis-angle, absolute pose (flat-hand) |
| `mano_{right,left}_betas` | [10] | zeros |
| `obj_link_poses` | [N, L, 4, 4] | object link poses (world) |
| `world_to_cam`, `K` | [N,4,4], [3,3] | camera (OpenCV), K for 480x480 |
| `joints2d_{r,l}`, `joints3d_cam_{r,l}` | [N,21,2], [N,21,3] | MANO joints, OpenPose order |
| `is_valid`, `right_valid`, `left_valid` | [N] | ARCTIC's rules: object centre in the image; wrist + >= 3 joints in the image |
| `min_dist_r`, `min_dist_l` | [N] | closest hand vertex to object point (m) |
| `hand_state`, `phase` | [N,2], [N] | hoi_gen labels at the nearest motion frame |
| `object_type`, `object_family`, `source` | | from the catalog |

Rotations are interpolated by slerp and translations linearly between the two motion frames around `src`.

MANO convention: `hand_pose` is absolute. ARCTIC's layers (`common.body_models.build_mano_aa`, `flat_hand_mean=False`)
add their `hands_mean`, so feed them `hand_pose - hands_mean`; this reproduces hoi_gen's hand vertices to 1e-7 m.

`kp/<seq>.npz`: `kp` [N, 2, 21, 2] detected hand keypoints (px, NaN = no hand), `score` [N, 2].

`splits/<protocol>_<split>.json`: `{"seqs", "frames": {seq: [j]}, "misaligned": {seq: [j]}, "types", "args"}`.
- `inst`: unseen instances of seen types (per type ~80/10/10; types with < 5 instances train only);
- `cat`: unseen types (whole types held out; the very large types stay in train).

A frame is *misaligned* when its detected hands are > 30 px (mean joint error) from the ground truth, or, with no hand
detected, when its feature similarity to the aligned render frame is < 0.05. A sequence with more than half its frames
misaligned is dropped (the generation diverged: e.g. an espresso machine at 74 px median, a waffle maker at 51 px,
against 7.6 px for a typical sequence). Train keeps every frame that passes; val every 4th; test every frame (ARCTIC's
acceleration metrics need consecutive frames), with misaligned frames listed to mask out like `is_valid`.
`splits/quality.csv` has one row per sequence (keypoint error, misaligned fraction, drift, kept).

## Reading it (arctic_env)

```python
from src.hoigen.reader import HoiGenSeq, build_mano_layers, field_targets
seq = HoiGenSeq("aoc__laptop_010")
mano = build_mano_layers()
tgt = field_targets(seq, [0, 1, 2], mano)   # dist.ro/lo [B,778], dist.or/ol [B,4000], clamped at 0.1 m like ARCTIC
seq.template()                              # [4000,3] centred canonical object points; [:600] = network input
seq.image_path(0)
```

## Fine-tuning InterField-SF

`scripts_method/hoigen_field.py` (arctic_env) fine-tunes an ARCTIC InterField-SF checkpoint on these splits and
evaluates checkpoints (`src/hoigen/field_data.py`, `src/hoigen/field_model.py`):

```bash
CUDA_VISIBLE_DEVICES=1 python scripts_method/hoigen_field.py train --load_ckpt logs/58e200d16/checkpoints/last.ckpt \
    --protocol inst --epochs 10 --batch_size 64 --lr 1e-5 --num_workers 24 --val_first --exp_dir logs/hoigen_ft_58e200d16
CUDA_VISIBLE_DEVICES=1 python scripts_method/hoigen_field.py eval --load_ckpt logs/hoigen_ft_58e200d16/checkpoints/last.ckpt \
    --protocol inst --split test --out logs/hoigen_ft_58e200d16/test_inst.json
```

- Network, loss (`loss_field.dist_loss`), optimiser and settings are ARCTIC's egocentric InterField-SF ones (Adam,
  lr 1e-5, batch 64, gradient clipping 150, distances clamped at 10 cm, rotation and colour augmentation, no scaling
  for the egocentric camera); bf16 autocast (4.2 GiB at batch 64).
- Input image: the whole 480x480 frame (bbox centre 240,240, scale 2.4), as ARCTIC uses the whole egocentric frame.
- Hands: ARCTIC's MANO templates and learned 195->778 upsamplers, unchanged.
- Object: each sample brings its own template (`v0.o`, the first 600 of its 4000 canonical points, centred). ARCTIC's
  learned 600->4000 object upsampler is a dense layer over the vertex order of its 11 meshes (half its weights
  negative, rows summing to -0.17, bias 0.063), so the object heads' 600 outputs are not distances on their own; it is
  replaced by inverse-distance interpolation from the 3 nearest template points. Consequence: the ARCTIC checkpoint
  has no meaningful zero-shot avg/oh on these objects (~143 mm, above the 100 mm cap); its zero-shot avg/ho is
  meaningful.
- Metrics: ARCTIC's avg/ho, avg/oh (mm, frames with the object in view and not misaligned) and acc/ho, acc/oh
  (m/s^2, over consecutive test frames at 24 fps), averaged over frames.

Results, `inst` test (428 sequences, 123,264 frames), from ARCTIC's P2 InterField-SF (58e200d16), 10 epochs
(`logs/hoigen_ft_58e200d16/`, ~16 min/epoch at ~17 it/s on one H100 when not shared):

| checkpoint | avg/ho (mm) | avg/oh (mm) | acc/ho | acc/oh |
|---|---|---|---|---|
| 58e200d16, zero-shot | 33.1 | (144, not meaningful) | 1.05 | 3.65 |
| fine-tuned, epoch 3 (lowest val loss) | 10.2 | 15.5 | 1.44 | 1.61 |
| fine-tuned, epoch 10 (last) | 9.8 | 15.9 | 1.44 | 1.70 |

Validation plateaus after ~3 epochs while the training loss keeps falling (0.016 at epoch 10 vs ~0.11 on val):
consecutive frames of a sequence are near-duplicates, so the model fits the training sequences.

### On ARCTIC's egocentric val set (P2)

Method `field_sf_knn` (`src/hoigen/arctic_wrapper.py`) is ARCTIC's `field_sf` with the object upsampler above (built
from each ARCTIC object's 600 `v_sub` points and its mesh vertices), so ARCTIC's own scripts evaluate the fine-tuned
checkpoints unchanged. The fine-tuned weights are merged with the original checkpoint's MANO entries to load strictly
(`logs/hoigen_ft_58e200d16/arctic_p2_val/epXX/checkpoints/last.ckpt`):

```bash
python scripts_method/extract_predicts.py --setup p2 --method field_sf_knn --run_on val --extraction_mode eval_field \
    --load_ckpt logs/hoigen_ft_58e200d16/arctic_p2_val/ep10/checkpoints/last.ckpt
python scripts_method/evaluate_metrics.py --eval_p logs/hoigen_ft_58e200d16/arctic_p2_val/ep10/eval --split val \
    --setup p2 --task field
```

| checkpoint | avg/ho (mm) | avg/oh (mm) | acc/ho | acc/oh |
|---|---|---|---|---|
| 58e200d16 (`field_sf`, re-run: identical to the original evaluation) | 8.83 | 9.18 | 2.42 | 2.29 |
| 58e200d16 with the interpolated object upsampler only | 8.83 | 178.3 | 2.42 | 6.94 |
| fine-tuned on hoi_gen, epoch 1 | 31.64 | 28.65 | 4.81 | 4.93 |
| epoch 3 | 23.37 | 26.77 | 5.23 | 5.43 |
| epoch 5 | 23.40 | 24.29 | 5.42 | 4.61 |
| epoch 7 | 21.85 | 23.87 | 5.01 | 4.49 |
| epoch 10 | 23.64 | 25.99 | 5.37 | 5.05 |

(all epochs: `logs/hoigen_ft_58e200d16/arctic_p2_val/ep*/results/agg_metrics_val_p2.json`; these checkpoints were
later deleted, the results remain)

With ARCTIC's original learned object upsampler instead (`--obj_upsampler learned`, a hoi_gen object's 4000 FPS-ordered
points fill the 4000 outputs), 1 epoch, batch 32 x 2 accumulation (GPU memory), evaluated with plain `field_sf`:

| run (1 epoch) | hoi_gen val avg/ho / avg/oh | ARCTIC P2 val avg/ho | avg/oh | acc/ho | acc/oh |
|---|---|---|---|---|---|
| 58e200d16, no fine-tuning | 33.2 / 32.2 | 8.83 | 9.18 | 2.42 | 2.29 |
| learned upsampler, trainable (`logs/hoigen_ft_origup_58e200d16`) | 11.9 / 22.6 | 42.11 | 37.74 | 5.78 | 4.19 |
| learned upsampler, frozen (`--freeze upsampling_o`, `logs/hoigen_ft_origup_frozen_58e200d16`) | 10.7 / 22.1 | 25.39 | 29.53 | 4.93 | 3.27 |
| interpolated upsampler (batch 64, above) | 11.0 / 16.4 | 31.64 | 28.65 | 4.81 | 4.93 |

One run each; the interpolated run moved by ~8 mm on ARCTIC between epochs 1 and 3, so single-epoch differences of a
few mm are within that swing.

Where they break (`scripts_method/hoigen_vis_compare.py`, every 12th P2 val frame; figures in
`logs/hoigen_compare_arctic/`):
- The object field collapses to a constant: both learned-upsampler fine-tunes predict ~55-65 mm for every object
  vertex (spread within a frame 1.3-1.5 mm, against 21 mm for the provided model), whatever the true distance. With
  the learned layer, output k is point k of an arbitrary hoi_gen object, which the network cannot locate, so the
  squared-error optimum is the average (55% of object vertices sit at the 10 cm cap); the heads output ~0 and the
  layer's bias (~63 mm) remains. Freezing the layer does not prevent it: the heads change.
- Hands out of view (21% of hand instances in P2 val; ~10% of hoi_gen frames): the provided model's hand->object
  error there is 6.7 mm, the fine-tuned ones' 42.8 mm (frozen) and 108.8 mm (trainable). In view: 9.4 -> 20.9 / 23.8 mm,
  contact predicted ~20 mm too far.
- ARCTIC's egocentric inputs are letterboxed (black bars top and bottom); the hoi_gen frames are square.

Fine-tuning on hoi_gen alone makes the model 2.5-3x worse on ARCTIC (and the ARCTIC model is 3.7x worse zero-shot on
hoi_gen, 33.1 mm avg/ho): the two domains differ (generated vs real images, 85 vs ~60 deg field of view, ARCTIC's
840x600 egocentric crops are letterboxed to a square while these frames are square, different objects), and the
weights drift away from ARCTIC with nothing pulling them back. Measuring whether hoi_gen data helps ARCTIC needs
ARCTIC training data in the loop (mixed training, or hoi_gen pre-training then ARCTIC fine-tuning) against an
ARCTIC-only run with the same schedule.

## Known limitations

- The generated video does not reproduce the conditioning exactly: besides timing, the object's shape can change
  (e.g. a waffle maker drawn larger and rounder than its URDF) and some generations diverge (an espresso machine whose
  hands and parts do not match). The keypoint check catches what shows in the hands; an object drawn differently
  with the hands still right is not caught. The feature similarity alone is a poor check: it is also low for small
  objects in static scenes that are well aligned.
- MediaPipe misses or misplaces some hands (gloves, heavy occlusion, motion blur); such frames fall back to the feature
  similarity check.
- The hands are MANO fitted to the SMPL-X hands that were rendered (~1 mm apart on average, up to ~13 mm at the
  wrist rim); the video shows SMPL-X's forearms.
- The camera's field of view (85 deg) is wider than ARCTIC's egocentric camera (~60 deg).

## Pre-training on hoi_gen in place of ARCTIC's allocentric stage

ARCTIC trains its egocentric InterField-SF in two stages (`docs/model/train.md`): the allocentric model (P1, 8 static
cameras, 20 epochs, ImageNet-initialised backbone), then a fine-tune on the egocentric images (P2, `--load_ckpt` of the
first). Here hoi_gen replaces the first stage: same settings (20 epochs, lr 1e-5, effective batch 64, ImageNet backbone,
no ARCTIC weights), with two data fixes:

- `--split_dir splits_v2`: the splits without the 42 sequences whose median hand-keypoint error is > 20 px (the
  generator moved or rescaled the object for the whole sequence), from `scripts_data/hoigen_filter_splits.py`; all
  other sequences and frames are unchanged.
- `--template_frame rest`: each object template turned into its resting orientation in the world (the URDF root's
  rotation at the sequence's first frame), so every template has the same up axis (world +y) and facing; URDF root
  frames otherwise differ between sources (mostly +z up, most aoc objects +y).

```bash
COMMON="train --load_ckpt '' --protocol inst --split_dir splits_v2 --template_frame rest --epochs 20 \
    --batch_size 32 --acc_grad 2 --lr 1e-5 --num_workers 24 --save_every 10"
CUDA_VISIBLE_DEVICES=0 python scripts_method/hoigen_field.py $COMMON --obj_upsampler knn     --exp_dir logs/hoigen_pre_knn_rest
CUDA_VISIBLE_DEVICES=1 python scripts_method/hoigen_field.py $COMMON --obj_upsampler learned --exp_dir logs/hoigen_pre_learned_rest
```

Batch 32 x 2 accumulation because these GPUs had ~6 GB free; ~25 min per epoch. Checkpoints: `best.ckpt` (lowest
val loss), `last.ckpt`, `epoch_10.ckpt`, `epoch_20.ckpt`. The ARCTIC egocentric fine-tune that follows needs ARCTIC's
egocentric training images (not downloaded here) and, with `rest` templates, ARCTIC's templates in the same
convention.

Results (`inst` test of `splits_v2`: 424 sequences, 122,112 frames):

| run | checkpoint | avg/ho (mm) | avg/oh (mm) | acc/ho | acc/oh |
|---|---|---|---|---|---|
| interpolated upsampler | best (epoch 16) | 9.13 | 7.32 | 1.30 | 0.96 |
| interpolated upsampler | last (epoch 20) | 8.93 | 8.10 | 1.40 | 1.18 |
| learned upsampler | best = last (epoch 20) | 9.07 | 20.92 | 1.37 | 0.79 |

With the learned upsampler the object side stays at ~21 mm on validation for all 20 epochs (its object field is near
constant, hence the low acc/oh); with interpolation it reaches ~7 mm. Against the earlier fine-tune of 58e200d16 (15.5 mm
avg/oh), this run changed three things at once (no ARCTIC initialisation, rest-orientation templates, splits_v2), so
the gain is not attributed to any one of them.

On ARCTIC's egocentric val set (P2), zero-shot (these models never saw ARCTIC), through ARCTIC's own scripts with
`--method field_sf_knn|field_sf_learned --template_frame rest|canonical` (`src/hoigen/arctic_wrapper.py`; the `rest`
rotations for ARCTIC come from `scripts_data/hoigen_arctic_rest_rot.py`: ARCTIC's world is z up, its egocentric camera
faces -y, hoi_gen's is y up facing +z):

| model | ARCTIC templates | avg/ho (mm) | avg/oh (mm) | acc/ho | acc/oh |
|---|---|---|---|---|---|
| 58e200d16 (trained on ARCTIC), for reference | canonical | 8.83 | 9.18 | 2.42 | 2.29 |
| hoi_gen pretrain, interpolated, best (epoch 16) | rest | 25.45 | 23.67 | 6.84 | 5.11 |
| hoi_gen pretrain, interpolated, last (epoch 20) | rest | 25.44 | 23.90 | 7.02 | 5.32 |
| hoi_gen pretrain, interpolated, best (epoch 16) | canonical | 25.48 | 26.63 | 6.85 | 5.16 |
| hoi_gen pretrain, learned upsampler (epoch 20) | rest | 24.50 | 30.30 | 6.54 | 3.29 |

ARCTIC's own allocentric InterField-SF (`1f9ac0b15`, P1, the stage before its egocentric fine-tune) on the same
egocentric val set, plain `field_sf` (`logs/arctic_p1_on_p2val/1f9ac0b15`): avg/ho 25.80, avg/oh 26.65, acc/ho 7.26,
acc/oh 6.43 - the same level as the hoi_gen pre-trained models above. `data/arctic_data/models/fb59bac27`, listed in
`docs/data/data_doc.md` as P1 InterField-SF, holds an ArcticNet-LSTM model (MANO/object regression heads and an LSTM,
no image backbone), so it cannot be evaluated as InterField.

## Stage 2: ARCTIC egocentric fine-tune of the hoi_gen pre-trained models

ARCTIC's own trainer and egocentric settings (`src/parsers/configs/generic.py`, `DEFAULT_ARGS_EGO`: 100 epochs, lr 1e-5,
batch 64, full precision, no lr decay, validation on `minival` every 5 epochs), starting from the pre-trained `last.ckpt`
as `docs/model/train.md` does with the allocentric model. Templates in the `rest` convention for every ARCTIC sequence
(`arctic_rest_rot_p2_train.npy`, `arctic_rest_rot_p2_val.npy`). Comet is disabled (`--mute`; placeholder keys).

```bash
export COMET_API_KEY=offline COMET_WORKSPACE=offline
python scripts_method/train.py --setup p2 --method field_sf_knn --template_frame rest --trainsplit train \
    --valsplit minival --load_ckpt logs/hoigen_pre_knn_rest/checkpoints/last.ckpt --mute --no_vis --exp_key hoigen_pre_knn_rest_ego
python scripts_method/train.py --setup p2 --method field_sf_learned --template_frame rest --trainsplit train \
    --valsplit minival --load_ckpt logs/hoigen_pre_learned_rest/checkpoints/last.ckpt --mute --no_vis --exp_key hoigen_pre_learned_rest_ego
```

Both on one GPU (batch 64 in full precision needs ~10.6 GB each); ~4-6 it/s each, 2,923 iterations per epoch.

Results (full P2 val, 34 sequences, 25,203 frames; `last.ckpt` as in ARCTIC's docs; `logs/hoigen_pre_*_rest_ego/results/`):

| stage 1 | stage 2 | avg/ho (mm) | avg/oh (mm) | acc/ho | acc/oh |
|---|---|---|---|---|---|
| ARCTIC allocentric (`1f9ac0b15`) | ARCTIC egocentric (`58e200d16`, provided) | 8.83 | 9.18 | 2.42 | 2.29 |
| hoi_gen, interpolated upsampler | ARCTIC egocentric | 8.91 | 11.50 | 2.48 | 2.36 |
| hoi_gen, learned upsampler | ARCTIC egocentric | 8.83 | 11.47 | 2.52 | 2.64 |

Both levelled off on `minival` from about epoch 35-45. One run each.
