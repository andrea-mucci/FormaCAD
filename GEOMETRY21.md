# Gen-21 editable reconstruction

Given upright registered observations in millimetres, the generator proposes a section loft. It predicts one of five structures. A solid can have no opening, one or two blind cavities, or one or two through openings. Two cavities share a floor. The [loft exporter](LOFT19.md) builds a STEP solid and optionally a FreeCAD feature tree.

## Reproduce the synthetic comparison

Run from the repository root with the project Python environment. Use fresh output directories. The optional native checks require the [FreeCAD setup](FREECAD.md). Omit both `--native` flags for STEP only. Reuse existing Gen-20 baseline weights if available.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.generate20_train --output runs/baseline
python -m cadbench.geometry21_train --output runs/geometry
python -m cadbench.geometry21_eval --weights runs/geometry/model.pt \
  --large runs/geometry/large.pt --previous runs/baseline/model.pt \
  --output runs/benchmark --native
python -m cadbench.geometry21_eval --weights runs/geometry/model.pt \
  --large runs/geometry/large.pt --previous runs/baseline/model.pt \
  --legacy --output runs/replay
python -m cadbench.geometry21 runs/benchmark/case-0/input.npz \
  --weights runs/geometry/model.pt --output runs/proposal --native
```

For an independent reconstruction, substitute your own NPZ. Use trusted inputs and keep files under ignored runs directories. Review the operation, estimated dimensions and uncalibrated scores in prediction.json. Check recipe.json and the resulting solid against the observations. In FreeCAD change Dimensions.Height or individual polygon nodes. For supported single-opening language edits see [the edit router](LANGUAGE21.md).

## What is learned

Each shape provides three training inputs, using points alone, depth alone and both together. Five height bands per modality become ten tokens with 54 measurements each, including radial summaries and evidence of horizontal floors. The transformer masks absent modalities. A pooled token predicts the operation, relative opening size and normalized floor height. The remaining outputs adjust observed radii in twelve directions at each of five levels.

| Checkpoint | Parameters | Width | Layers | Heads | AdamW learning rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| model.pt | 72,531 | 64 | 2 | 4 | 0.001 |
| large.pt | 1,014,307 | 176 | 4 | 4 | 0.0005 |

Both start from random weights. Each sees 540 generated shapes, with 600 updates of 32 examples sampled with replacement. The objective adds operation cross entropy, three times masked dimension error and nine times outline error. Both errors are absolute. This is a single seed and update budget with different learning rates. It cannot isolate a universal effect of parameter count.

## What is fitted after prediction

Use `--modalities points` for XYZ points_mm and optional aligned outward unit normals. Use `--modalities views` for three signed 64 × 64 depth_mm maps, Boolean mask, pitch_mm and center_mm in the [Gen-16 convention](ORGANIC16.md). The default takes both in a shared frame. Face openings toward positive Z.

By default the decoder checks for a sampled floor. When normals are present, it separates inward and outward samples, fits periodic outer contours and estimates inner scale or two circular openings. Dense thin shells can use 40 vertices per section. The operation choice always comes from the network. Use `--network-only` to disable these observation-based adjustments. Deterministic interpolation and clearance constraints still apply. Without orientation evidence the pair starts on the X axis.

A single opening scales the outer contour radially, so wall thickness varies. Offset handles, branching interiors, sealed voids and changing opening counts are outside this representation. Incorrect orientation, uneven sampling and noisy normals can mislead the fit. Verify small gaps and wall thickness independently before printing.

## Synthetic results

Training varies taper, bulge, drift and even angular harmonics. The 60 new test shapes use odd harmonics and independent seeds. They include 12 thin shells and 24 paired openings. The separate replay uses 60 older Gen-20 test shapes. Both comparisons measure material intersection over union using a 64 × 64 scan grid on triangulated section recipes. Thin walls are sensitive to resolution. Failed proposals score zero and count as incorrect. A correct result requires the expected structure label and an accepted triangulation. The thin-shell and paired-opening columns show mean IoU on their respective subsets.

| Generator | Correct on new / 60 | New mean IoU | Thin shells | Paired openings | Earlier mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gen-20 | 35 | 75.14% | 33.46% | 82.99% | 89.12% |
| Compact before refinement | 60 | 74.10% | 39.30% | 80.20% | 85.59% |
| Large before refinement | 60 | 74.35% | 42.28% | 79.06% | 85.16% |
| Compact with refinement | 57 | 90.30% | 91.55% | 82.86% | 93.36% |
| Large with refinement | 57 | 90.29% | 91.55% | 82.86% | 93.35% |

The paired comparison uses the same designs for both sizes. The intervals below resample whole designs 10,000 times and take the 2.5th and 97.5th percentiles. They describe variation across these shapes. They omit variation across training runs.

| Large minus compact, percentage points | New shapes | Earlier shapes |
| --- | ---: | ---: |
| Before refinement | +0.2516 [-0.5024, +1.1672] | -0.4260 [-1.1715, +0.4508] |
| With refinement | -0.0182 [-0.0551, +0.0005] | -0.0085 [-0.0258, +0.0003] |

Use the compact checkpoint for these shapes. Increasing parameter count by roughly fourteen times gave no clear improvement on either set. Refining against oriented samples raised compact mean IoU by 16.20 percentage points on the new set. On thin shells the gain was 52.25 points.

Both networks predicted all 60 structures correctly before refinement. Refinement rejected three paired-opening proposals for each size. Keep a pre-refinement candidate available for review when this happens. Gen-20 cannot represent paired openings, yet it scored 82.99% overlap on them because the exterior accounts for most material. Check the number and placement of openings separately.

We selected five compact outputs for STEP checks in advance. Four reopened, with overlap from 83.27% to 98.49%. The fifth failed the opening containment check before export and remains in the denominator. Two of the reopened designs also passed FreeCAD checks at the original height and after a 5% increase.

See [aggregate scores](results/gen21/geometry.json) for medians, subset sizes, point-only and view-only comparisons and STEP checks. Only selected examples undergo STEP and native checks. These synthetic tests measure interpolation across related shapes. Real scans and unfamiliar object families need separate evaluation.
