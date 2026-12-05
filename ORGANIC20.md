# Editable organic sections

The adaptive fitter uses a complete triangular mesh in millimetres. It estimates section geometry directly and exports an editable approximation. Review provenance, scale, orientation and topology before use. Keep community inputs, fits and measurements private. Use a restricted environment for unfamiliar files.

```sh
umask 077
python -m cadbench.organic20 runs/input.stl --axis z --sections 13 --sides 32 \
  --native --output runs/organic-fit
python -m cadbench.loft19 build runs/organic-fit/recipe.json --native --output runs/another-build
```

Choose fresh output directories. Omit `--native` for CadQuery and STEP alone. Native export needs the [FreeCAD environment](FREECAD.md). Open part.FCStd and change Dimensions.Height. Edit Radius or Nodes on an individual section. Recheck the entire wall after editing either the outer surface or the opening. The local frame and source-axis mapping follow the [Gen-19 convention](LOFT19.md).

## How sections are selected

The fitter first performs the existing closed-mesh section survey. It samples 129 equally spaced levels from the cavity floor to the top, or over the entire height for a solid or through opening. End probes move slightly inside the mesh. A separate bottom contour closes a cavity floor.

* **Near-circular sections.** A least-squares circle must match each sampled vertex and edge midpoint within 0.15% of the fitted radius. Up to one opening is supported on this path. The algorithm adds section levels at high interpolation residuals, then refits center positions and radii together across the sampled heights. This path can spend up to four times the requested section count, capped at 65 plus a possible bottom. Ruled lofts through analytic circles retain editable radii. The section centers can move with height.
* **Other contours.** Candidates include the original polygon fit and corner approximations at cosine-spaced and adaptive heights. Adaptive spacing uses changes in directional extent and area, including each opening. An optional correction offsets polygon chords toward nearby contour samples, limiting vertex motion to 15% of the shorter adjacent edge. A 96-line cross-section estimate ranks candidates by mean missing plus extra area. The fitter tries polygon builds in this order and skips failed geometry checks. Ranking uses linearly interpolated vertices. OCCT can choose different correspondences. Check the reopened result independently.

Use `--polygon-only` when small facets are intentional or a downstream consumer requires polygon nodes. The Python equivalent is `organic20.fit(tri, axis="z", sections=13, sides=32, circular=False)`. Both paths return recipes accepted by `loft19.body`, `loft19.export` and the build command. Circle recipes use schema `formacad.circle-loft20.v1` and store each ring as three millimetre values in the order center X, center Y, radius. Polygon recipes retain their previous schema.

## Verification

```sh
python -m unittest tests.test_organic20 tests.test_loft19
python -m cadbench.organic20_eval --native --output runs/organic-check
```

The synthetic benchmark compares both fitters on the same eccentric thin neck and scalloped cup meshes. Each exported STEP is reopened and tessellated. A shared scanline grid estimates missing and extra material and intersection over union. Native checks reopen the FreeCAD document and recompute at original and 5% greater height. These are deterministic development fixtures.

The [section topology limits](LOFT19.md) still apply. Narrow or rapidly changing details between probes can disappear. The external base below a cavity floor is approximated by one span. Sealed voids, many branching forms, crossing openings and arbitrary sculptures remain unsupported. Circle detection can smooth intentional small details. Volume agreement alone cannot establish wall placement, mechanical tolerances or printability. Inspect the fit and slice it before printing.

To compare existing trusted exports against a reviewed source in its original frame, run the following command. Supply directories containing recipe.json, checks.json and part.step. Output keys follow the zero-based order of the input directories. The tool reopens the STEP files and uses common scanline grids at 160 and 320 samples per axis. Confirm that all recipes came from the same source and units. Adding a candidate can shift the grid bounds.

```sh
python -m cadbench.organic20_eval --source runs/input.stl \
  --fits runs/prior-fit runs/organic-fit --output runs/compare
```

In the [recorded synthetic run](results/gen20/organic.json), material overlap rose from 67.20% to 99.56% on the neck and from 64.09% to 80.35% on the scalloped cup. The neck used 37 levels including the bottom. Both scalloped fits used ten levels. All four native documents passed the height edit check.
