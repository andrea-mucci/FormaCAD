# Topology checks in Gen-27

A very thin floor can distinguish a blind pocket from a through hole. Losing it may change total volume only slightly. Gen-27 gives the section layout and candidate ranking explicit information about regions, openings and tunnels. Each remains a prediction from incomplete observations.

## From a field to an editable candidate

The geometry module takes a 64 × 64 × 64 array of predicted occupancy in Z, X, Y order. Its center and spans use world X, Y, Z coordinates in millimetres. Previous candidates are checked Gen-26 meshes in that same frame with their reopened CAD tunnel counts. Never supply the original reference mesh as a candidate.

1. Smooth scores with a Gaussian of width 0.7 grid cells (standard deviation) and threshold at 0.5. Keep the largest face-connected solid and reject the attempt if it loses more than 8% of material. Fill enclosed cavities because the current CAD representation expects a single boundary shell. Record the loss fraction and number of filled cells. Exterior background uses 26-neighbor connectivity.
2. Crop empty end planes while retaining their physical offsets. Divide the occupied height into up to ten contiguous bands. Within each band choose one observed binary plane to represent it. This lets a narrow gap or opening survive even if averaging adjacent planes would close it.
3. Dynamic programming minimizes total mismatch plus two cells per band. Matching two planes costs their number of different pixels plus 2% of plane area for each unit of difference in region or enclosed opening counts. Counts are uncapped. Material uses four neighbors and background uses eight within a plane. The best representative minimizes the sum of those costs within its band.
4. Trace and simplify the chosen contours, with a work limit of 720 polygon vertices across all bands. Fuse extrusions, reopen STEP and check single-shell validity, volume and tunnel count against the compressed stack. The tunnel estimate uses the layer and contact Euler characteristics described in [Gen-25](GEN25.md).
5. Check reopened midpoint region and hole counts. Rasterize the reopened solid at the original resolution. At representative heights require a unique mutual best overlap between each original and replayed region, including enclosed openings. Check lateral material-to-opening adjacency and the identities of overlapping regions and openings across adjacent bands. This can detect changed branch connections even when counts stay constant.
6. On refusal retry once with stronger smoothing (1.05 cells) and at most seven bands. Publish only a successful checked candidate. Both attempts can fail. Earlier checked candidates remain available.

The fine candidate uses the [editable section format](SECTIONS23.md). Its side walls are stepped. Smooth Gen-26 lofts remain among the alternatives. To replay or edit an available fine candidate, work locally and choose a fresh output directory.

```sh
umask 077
python -m cadbench.sections23 runs/example/fine/recipe.json --output runs/rebuilt
python -m unittest tests.test_geometry27
```

Rebuilding checks the edited recipe as CAD. Editing can change its relationship to the initial observations. Inspect the new result again.

## Ranking without reference geometry

The original unsmoothed field supplies a volume score. The numerator sums predicted material inside the rasterized candidate. The denominator counts occupied candidate cells and adds predicted material outside them. Everything is measured inside the registered box.

The smoothed field supplies two more signals at thresholds 0.40, 0.45, 0.50, 0.55 and 0.60. These are correlated sensitivity probes. They do not constitute independent predictions.

- **Tunnel support** counts the fraction of all five thresholds where the estimated single-shell tunnel count matches the reopened CAD genus. Missing estimates contribute zero.
- **Section support** averages exact matches of region and hole counts across sampled planes and usable threshold masks. The probes take every third plane from index one on all three axes. The score is zero without a usable mask.

The ranking score adds 0.12 times tunnel support and 0.10 times section support to volume agreement. These fixed heuristic weights allow a slightly less voluminous match to retain a supported opening. The score can exceed one. Interpret it only for ordering alternatives within a case. Per-candidate diagnostics expose all terms. The topology warning flags missing tunnel estimates or differing tunnel counts among estimates and candidates. Every selection needs review, including cases without a warning.

## Limits

Compression can still omit a transient feature. The strict contact checks compare the compressed masks with their reopened solid at grid resolution. They cannot prove fidelity to the unknown object, preserve sealed internal voids or certify features below a cell. Near contacts, small displacements and repeated branches can change connectivity. Check openings, walls and clearances against design intent before manufacturing. Supply additional observations when candidates disagree.

## Offline comparison

After running all four synthetic examples, export a local HTML file. The exporter requires a synthetic manifest and a new output path.

```sh
python -m cadbench.view27 --root runs/demo27 --output runs/examples27.html
python -m unittest tests.test_view27
```

Open the file in a browser. Drag a solid to rotate the three views together. Switch to horizontal sections and move the height slider to inspect individual openings. The right panel can display the selected Gen-27 result or any available alternative. Its threshold estimates and ranking evidence come from the predicted field. The overlap beneath each solid uses the complete synthetic reference for evaluation.
