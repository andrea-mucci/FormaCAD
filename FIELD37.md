# Occupancy with missing cameras

[Gen-37 overview](GEN37.md) · [Registered observations](FIELD27.md) · [Release intake](INTAKE33.md)

This experimental field estimates the probability of solid material at each location. It can use three, two, one or zero depth cameras alongside oriented surface points. It assumes a registered bounding box and outward normals. A missing camera supplies no free-space constraint. A measured empty pixel supplies evidence of free space. The network sees the count of cameras alongside sorted depth features and signed distances to nearby tangent planes.

## Inference

Use the CPU environment and a trusted local checkpoint. Write a NumPy archive with numeric arrays only. Supply the following fields.

| Field | Convention |
|---|---|
| points | N × 3 in normalized XYZ coordinates, 20 to 65,536 samples |
| normals | N × 3 outward unit normals in the same normalized frame |
| center_mm, span_mm | Physical box centre and positive full lengths, three values each |
| depth_x, depth_y, depth_z | Optional square front-depth arrays. Omit missing cameras. Use minus infinity for measured empty rays |

For a physical point, subtract the centre, divide by the span componentwise and add 0.5. Multiply physical normals componentwise by the span and renormalize. Cameras look from the positive axis. Store the largest normalized coordinate on each ray. The two image indices follow the other axes in increasing axis order. For example, depth_y is indexed by X then Z. Samples lie at pixel centres across the unit square. The existing three-view adapter in observations23.frame produces this convention from complete Gen-22 captures. Keep the frame fixed when masking cameras.

```sh
umask 077
.venv/bin/python -m cadbench.field37 --weights "$MODEL" --observations "$CAPTURE" \
  --side 32 --output runs/partial-field.npz
```

The output contains probabilities at cell centres in Z, X, Y order, the physical frame, camera availability and a checkpoint digest. Side 64 is available for inspection. Evaluation uses side 32. Sampling more locations does not recover features below the input resolution. Treat the result as a preview. Check sections, thin walls, connected regions and openings before [CAD conversion](ORGANIC37.md).

## Fit and compare

Start from the original synthetic Gen-27 checkpoint trained on 192 grids. A zero-initialized extra input weight leaves its predictions unchanged at initialization. Fine-tune all 6,657 parameters independently with seeds 3701–3703, AdamW at 0.0007, gradient norm limit 2 and 1,000 batches of 1,024 queries sampled with replacement. Use binary cross entropy against triangle scanline occupancy. The control uses identical observations, missing-camera encoding and threshold with the original weights frozen.

Each training mesh supplies 4,096 uniformly selected cells in each of six conditions. The full condition uses 2,048 oriented points and three depth images. The other five reuse the same 512 points with Gaussian noise of 0.003 per normalized coordinate and 0.04 per normal component before renormalization. They retain all three cameras, X alone, Y alone, Z alone or none. The box comes from the original registered capture. Points cover the whole surface. This simulates sensor loss after registration. A single photograph or a one-sided scan is a harder task.

Use reviewed CC BY-SA 4.0 training releases in chronological order. Repeat the batch option for each release. Each history file lists the ordered bounded index directories used at admission, one per line. The trainer replays license and exclusion checks, verifies protected project identities and rejects duplicate geometry. Each historical evaluation release must already be in every training exclusion list. Use a fresh private output directory.

```sh
umask 077
p=.venv/bin/python
"$p" -m cadbench.field37_train --base "$BASE" \
  --batch "$TRAIN" "$EVIDENCE" "$POLICY" "$HISTORY_FILE" \
  --evaluation "$TEST" "$REVIEWS" --output "$STUDY"
```

Repeat the evaluation option for additional historical releases. For a newly collected evaluation release, freeze the checkpoints first. Screen the new release against the complete prior history, including every training index. Replay that screening before scoring. Supply the same ordered paths used at admission.

```sh
mapfile -t history < "$NEW_HISTORY_FILE"
"$p" -m cadbench.field37_eval --base "$BASE" --study "$STUDY" \
  --release "$NEW_TEST" --reviews "$NEW_REVIEWS" --history "${history[@]}" \
  --output "$STUDY/fresh.json"
```

For a Git evaluation release, pass its evidence root as the reviews argument and add the Git policy file with `--git-policy`. The default verifier expects a Commons review directory.

All 32³ cells are evaluated at probability 0.5. Report mean volumetric intersection over union, boundary error within one dilation and erosion, agreement on six-connected component count and agreement on material and hole counts per horizontal slice. Each mesh has equal weight within a condition. Adapted means average all three seeds. Related meshes and repeated conditions are dependent observations. Count projects and creators separately. Keep evidence, credits, inputs, results and weights private. A coarse grid can erase a real tunnel even in the reference.
