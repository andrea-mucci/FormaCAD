# Editable sections for changing topology

A handle can split a horizontal slice into two islands that join again above the opening. A conventional loft with one outer ring at every height cannot express that split. This deterministic reconstruction accepts a complete, closed triangular mesh. Each height interval gets its own planar sketch with any supported arrangement of islands and holes. OpenCascade extrudes these sketches and fuses the results. The JSON recipe is editable and the STEP solid is a derived export.

## Reconstruct and edit locally

Use the project Python environment. Supply a connected, consistently oriented STL or triangular OBJ in millimetres with the desired stacking direction along Z. Keep source files, recipes and exports in private storage. Choose a new output directory each time.

```bash
umask 077
python -m cadbench.sections23 runs/input.stl --layers 8 --output runs/sections
cp runs/sections/recipe.json runs/edited.json
# Adjust the copied recipe in a text editor, then rebuild it.
python -m cadbench.sections23 runs/edited.json --output runs/edited
```

For example, raise the last number in `levels_mm` by 1 to extend the top layer by one millimetre. Each pair of consecutive heights bounds one entry in `layers`. Each layer lists regions with an `outer` polygon and a list of `holes`. Write every polygon counterclockwise in absolute XY millimetres. Omit the repeated closing vertex. To preserve a vertical opening across layers, edit each corresponding polygon. Dimensions do not propagate automatically. The source genus is historical metadata.

## What the checks establish

The extractor gives priority to large horizontal ledges when placing boundaries, subdivides the remaining spans, then traces mesh intersections near each interval midpoint. It keeps up to 32 high-deviation corners per loop. It checks that contour simplification preserves nesting. Replay accepts up to 64 vertices per polygon, 16 loops per layer, 24 layers and 1,600 vertices overall. Invalid coordinates, crossing or touching boundaries in a layer, and incorrect hole assignments cause rejection.

Both the fused shape and reopened STEP must pass kernel validity checks and agree with the volume computed from the sketches. The result must have one solid and one shell. Reopening must preserve the shell genus. This count measures independent tunnels. Compare the reported CAD and source counts. A difference flags lost or added topology. A match can still hide missing branches, misplaced holes or dimensional error. The command exports diagnostic geometry even if the source count differs.

Curves become stepped polygonal surfaces. Narrow features between probes can disappear, and thin or sharply slanted branches may disconnect. More layers may help but increase Boolean cost. Assemblies and sealed internal voids fall outside this representation. Review sections, connectivity, clearances and wall thickness before printing. The recovery process uses the full mesh, so evaluate it separately from neural inference with sparse observations. It recovers neither the original feature history nor design intent.

## Compare four constructed examples

Run the full-mesh selector and build a self-contained comparison page in a fresh directory.

```bash
python -m cadbench.demo23 --output runs/demo23 --html runs/demo23/examples.html
```

The command saves the exact source triangles as OBJ, a decision for each example, the successful recipes and STEP files, and a summary. Open the HTML locally to rotate the source and recovered part together. Selection uses the source tunnel count and a 64 × 64 scanline grid. The audit measures material overlap again with 96 × 96 scanlines. Questions count as zero.

| Example | Selected method | Audit overlap |
| --- | --- | ---: |
| Loop handle | Stacked extrusions | 87.91% |
| Branching cradle | Stacked extrusions | 96.51% |
| Three wells | Stacked extrusions | 99.66% |
| Leaning cup | Loft | 98.99% |

All four received proposals, with mean overlap of 95.77%. The handle illustrates the visible steps left by eight layers. These deliberately constructed examples demonstrate representation limits. They cannot estimate performance on unfamiliar designs.
