# Tilted arcs and loops

These procedural shapes stress small cross sections, oblique surfaces and narrow passages. The centerline moves radially and vertically as it turns. An elliptical cross section varies in size along the path. A full turn closes into a loop. Shorter arcs have planar end caps. Each shape has a random rigid rotation.

The default index stores 3,840 training recipes with one to three waves and 256 evaluation recipes with four or five waves. Both splits alternate between arcs and loops. The index is compact. Each row regenerates its reference mesh and registered observations on demand. Each generated reference passes winding, connectivity, manifold, volume and Euler checks. A normalized mesh fingerprint detects exact duplicates at the project's quantization precision. Similar shapes can still occur. The checks do not guarantee printability or absence of self-intersections.

## Generate and edit

```sh
umask 077
python -m cadbench.sweeps29 dataset runs/sweeps29.jsonl
head -1 runs/sweeps29.jsonl > runs/loop29.json
python -m cadbench.sweeps29 export runs/loop29.json runs/loop29
```

Edit the recipe fields and export again to a new destination. Radius is in millimetres. Thickness ratio scales the radial **semi-axis** relative to the centerline radius. Aspect scales the vertical semi-axis. Bend and taper are dimensionless. Angle is in degrees, phase and rotation vector in radians. The recipe retains the editable dimensions. STL is sampled at 48 angular stations and 16 perimeter points. The output observations use the same convention as the Gen-29 reconstruction command.

## Transfer experiment

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.sweep_train29 train --weights "$FIELD28" --output runs/transfer29
python -m cadbench.sweep_train29 evaluate --weights "$FIELD28" --output runs/transfer29
```

Training regenerates the first 96 training recipes from their seeds and mixes them with replay from 32 familiar examples. Half the sweeps use 64³ targets and half use 128³. A raster audit gates local topology supervision when the sampled grid disagrees with the recipe. The model starts from the primary Gen-28 field and takes 150 mixed updates. The remaining recipes are available for scaling studies.

Evaluation compares regularized 64³ predictions with the parent checkpoint on the first 24 held-out sweeps and 24 familiar synthetic test shapes. Topology agreement compares grid component, tunnel and cavity counts. Very thin parts can already be broken in that reference raster. This is a single adaptation run against the unchanged parent. Extra optimization, replay and new examples all change together. The experimental checkpoint is separate from the primary pipeline.

## Results

On the 24 higher-wave sweeps, adaptation raised mean occupancy IoU from 96.06% to 97.31%. Both fields matched all three grid topology counts on 23 designs. On the 24 familiar shapes, overlap moved from 92.49% to 92.44% and exact grid counts fell from 10 to 9. All 96 training grids passed the topology supervision gate. Keep the adapted checkpoint experimental pending broader tests. See the [aggregate results](results/gen29/transfer.json).
