# FormaCAD Gen-18

Gen-18 connects three workflows. The [private geometry model](LEARN18.md) matches a point cloud to depth observations under different orientations. The profile fitter approximates a surface with an editable solid of revolution. The [native reader](NATIVE18.md) recovers stored FreeCAD relationships when a source document exists. The [Gen-16 language editor](GEN16.md) and [Gen-17 text retrieval](MULTI17.md) remain available. This release does not train a larger language model.

Use the repository Python environment, SciPy, NumPy, PyTorch and CadQuery. Configure [FreeCAD](FREECAD.md) for native output. Run commands from the repository root. Keep private inventories, fitted weights, exports and reports under ignored local storage.

## Try reconstruction without private data

```sh
umask 077
python -m cadbench.form17 build --profile pear --texture twisted \
  --width-mm 46 --height-mm 78 --output runs/example18
python -m cadbench.revolve18 fit runs/example18/surface.npz \
  --axis z --rings 11 --output runs/profile18
python -m cadbench.revolve18 build runs/profile18/recipe.json \
  --native --output runs/solid18
python -m cadbench.revolve18 build runs/profile18/recipe.json \
  --height-mm 90 --wall-mm 2 --floor-mm 3 --native --output runs/vessel18
```

The fitter accepts a trusted local Gen-16 surface array. Choose X, Y, Z or the largest principal component with `--axis pca`. The latter can be unstable for nearly symmetric objects. The output uses local Z. The fit report records the origin and basis columns to map points back into source coordinates.

Every fifth point in a deterministic shuffle is withheld. Only fitting points determine orientation, center, extent and radii. At each evenly spaced station the 80th percentile of nearby radii estimates an outer profile. Sparse stations borrow the nearest 16 observations. The recipe stores 3 to 33 editable radii and a height in nominal millimetres. Check units independently.

Inspect the fit report before building. The error measures distance from withheld points to the nearest revolved profile segment, including caps. The comparison cylinder uses the same axis and median fitting radius. Both errors are divided by the diagonal of the fitting box for comparison across scales. A low one-way error can hide extra material. With native batch export the reverse diagnostic also samples the rebuilt surface and measures distances to the full observed point set. It includes sampling error.

The initial result fills the interior. Optional wall and floor values are user choices. Wall thickness is radial, so the perpendicular thickness can be smaller on steep slopes. The native floor follows a fixed fraction of height. Rebuild from JSON to change that fraction or switch between solid and hollow. Holes, handles, threads, branches, off-axis details and the original design intent cannot be recovered by this representation.

## Edit the native document

Open part.FCStd and edit Height, Radius1 or another property under Dimensions. A fully constrained meridian sketch drives a 360-degree revolution. The builder creates a new document from numeric inputs only. It never opens a downloaded project. Keep the source recipe and provenance with exported files.

Each build checks a single valid OCCT solid, reopens STEP and verifies STL topology and volume. With `--native`, it also reopens the FreeCAD file separately for the initial shape, a 10 percent height increase and a 5 percent change to the second radius. Each result is compared against an independently built CadQuery solid by volume and symmetric difference. These checks establish consistency of the approximation. Inspect manufacturing suitability separately.

```sh
python -m cadbench.demo18 --output runs/synthetic18
python -m cadbench.revolve18_eval --dataset runs/local/bounded --output runs/fits18
python -m unittest tests.test_revolve18 tests.test_native18 tests.test_learn18 tests.test_transfer18
```

The [public benchmark](results/gen18/recovery.json) covers 54 synthetic upright shapes from six related families. All 54 beat the cylinder on the one-way metric. Median normalized error was 1.27 percent versus 4.01 percent. Two examples exercise native editing. These controlled shapes favor a radial representation.

## Train, compare and explore privately

Follow [the training guide](LEARN18.md) for inventory checks, grouped splits, training and retrieval. The new weights depend on locally reviewed geometry. No community-derived checkpoint is published. The [organic pipeline](ORGANIC16.md), [3MF importer](ASSEMBLY17.md) and [GrabCAD importer](GRABCAD17.md) prepare inputs. A public listing, login or mesh validity alone cannot establish permission. Preserve upstream credit and change history and check embedded license conflicts. Use authorized open distribution for scale.

```sh
python -m cadbench.transfer18 --training runs/local-fit \
  --dataset runs/separate/bounded --output runs/transfer18.json
python -m cadbench.gallery18 --training runs/local-fit \
  --dataset runs/new-pool/bounded runs/separate/bounded \
  --output runs/explorer18.html
```

Transfer evaluation uses stored aligned arrays of equal point count. It rejects matching IDs, project or family keys, source URLs, raw hashes and known normalized geometry fingerprints against the development pool. Near duplicates and creator overlap can still occur. Related components and multiple exports are separate records. Compare both directions with the span and descriptor baselines. Identifying another observation of the same object differs from understanding a description or generating geometry.

The offline explorer includes private vectors, credits, previews and recipes. Training and holdout badges refer to the supplied run. Other records were outside its listed split. The mixed gallery is exploratory. Select a reference to rank the visible collection. The reference stays in the results. Smaller distances are closer within each method. Expand a card to save an upright fitted recipe. Carry the original credit and permissions forward when using a derived shape. Use only trusted, locally generated inventories, arrays and checkpoints.
