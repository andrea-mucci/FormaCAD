# FormaCAD Gen-19

Start with the [Gen-18 environment](GEN18.md). Run from the repository root. Keep local data and outputs under ignored runs directories, use a restrictive umask and choose fresh output directories. Check input terms, attribution and dimensions before processing. The repository includes implementation, tests and a synthetic reconstruction benchmark. Real examples, human descriptions, fitted checkpoints and their scores stay local.

## What to try

1. [Reconstruct a mesh](LOFT19.md). Fit asymmetric sections, including through openings and cavities, export STEP and edit the new section geometry in FreeCAD. Compare occupied volumes after reopening. A valid export can still have a badly displaced wall.
2. [Search by shape](UNIFIED19.md). Train one shared encoder for point statistics, depth statistics and a small synthetic vocabulary. Compare retrieval with one modality removed, deliberately mismatched descriptions and simpler baselines. Reserve external geometry for evaluation.
3. [Complete a native history](HISTORY19.md). A separate sequence model predicts cut or fuse from ordered primitive dimensions. This requires known primitives, placements and bindings. It does not infer an arbitrary feature tree from a scan.
4. Screen a triangular mesh for candidate build orientations and optionally correct winding.

These are separate experiments. The shared retrieval encoder does not yet drive the section fitter or the history model. No pretrained language service is required.

## Offline gallery

Use only trusted local Gen-16 indexes with reviewed permission for private evaluation. The builder verifies stored array digests, checks IDs and uses the supplied private checkpoint. The resulting HTML contains derived geometry, attribution and embeddings. Keep it private with the source inventories.

```sh
umask 077
python -m cadbench.gallery19 --dataset runs/gallery-a runs/gallery-b \
  --weights runs/fit19/model.pt --output runs/explorer.html
```

Open the file locally. Choose a reference to search by points. Switch to points and words to change the four attributes. The gallery compares each query against depth embeddings. It precomputes all 81 word combinations per reference with joint attention and stores those vectors at signed 16-bit precision. Close scores can change order. The displayed attributes come from the reference points. The search filter operates on metadata separately. Only explicit source links need a connection. A mixed gallery is for exploration and includes no independent accuracy estimate.

## Build orientation and winding

```sh
python -m cadbench.print19 runs/input.stl --bed 220 220 250 --angle 45 \
  --repair-winding --output runs/orientation
```

Use millimetres. Substitute the usable rectangular build volume. The optional repair propagates consistent edge directions, checks signed volume and rereads a separate OBJ. It cannot fill holes or merge components. Omit the flag to inspect an already oriented mesh. Inputs must pass the bounded triangle checks.

The report tests the six axis directions, allowing an XY swap for fit. A suggestion requires fit and a flat contact face. Ranking favors less projected downward area within the specified angle of horizontal, then larger contact and lower height. Projected faces can overlap. Check stability, bridges, supports, walls, strength and clearances in a slicer before printing.

## Verification and next experiments

```sh
python -m unittest tests.test_gallery19 tests.test_unified19 tests.test_loft19 tests.test_history19 tests.test_print19
```

See the [synthetic material comparison](results/gen19/loft.json). The earlier fitter uses sampled points and the new fitter uses triangles. This compares complete pipelines. For future work, measure wall errors locally and refine high-error sections. Collect independently written descriptions with contrastive examples where a word changes the intended match. Keep creators and related projects together, freeze a fresh gallery and require a gain over geometry alone before scaling. Expand native training with ambiguous tools where height alone cannot determine intent.
