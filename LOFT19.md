# Recovering asymmetric sections and openings

Gen-19 fits a new editable approximation to one reviewed, connected triangle mesh in millimetres. The input must be a closed, consistently wound STL or triangular OBJ. Confirm units and provenance first. Keep source files and derived geometry private unless their use has been separately cleared. Run geometry libraries in a restricted environment for untrusted files.

## Fit and edit

```sh
umask 077
python -m cadbench.loft19 fit runs/local/input.stl --axis z --sections 9 --sides 16 --native --output runs/local/first
# Edit the saved numeric recipe, keeping all rings ordered.
python -m cadbench.loft19 build runs/local/first/recipe.json --native --output runs/local/edited
```

Choose a fresh directory each time. Omit `--native` for CadQuery and STEP alone. Native output requires the [FreeCAD environment](FREECAD.md). Start with modest section counts. Complex cuts can require substantial memory.

Open part.FCStd and change Dimensions.Height. Every section elevation tracks that height. Expand the loft and edit a polygon’s Nodes to move an individual contour. Recheck wall clearance, shape validity and fit after edits. The exported model is in the local section frame. To restore a local point to the source frame, add source.origin_in_permuted_mm and assign those three coordinates back to the source axes in source.local_order.

The recipe stores ordered outer XY polygons and up to two matching series of opening polygons. Each series can shift, taper or change outline independently. The levels array specifies normalized elevations. A floor_index of zero carries openings through the bottom. Gen-19 fits start a blind opening at level one. The updated builder accepts any shared floor_index with at least two remaining opening levels. Change the corresponding level to adjust that floor while retaining increasing heights. The original mesh remains unchanged.

## Supported shapes

The fitter checks manifold connectivity and winding. It considers each interval between distinct vertex heights along the selected positive axis. Oriented edge crossings give an outer loop and possible inner loops. The accepted sequence has one outer contour throughout and at most one transition to one or two top openings. Simultaneous openings must share a floor or both pass through. Euler characteristic provides a separate genus check. Try another axis if the intended opening is transverse.

The fitter uses cosine-spaced sections, adding a bottom section when a cavity has a floor. Endpoint probes move 0.1% into the sampled span to avoid coplanar caps. Shared radial samples preserve angular correspondence when all contours admit a common center per section. Otherwise the fitter simplifies each loop by geometric deviation and aligns cyclic vertex order. Two cavities are ordered by mean Y. Crossing or swapping cavities are outside the intended scope.

The resulting ruled loft uses straight polygon edges and solid cuts. Checks include polygon intersections, containment at stored levels, valid single solids, cut volumes and STEP volume after reopening. Native verification reopens the generated document, checks recomputation at original height and 5% taller, and checks both native STEP volumes and heights. These checks cannot prove surface equivalence, minimum wall thickness, self-intersection freedom or printability. Narrow rims, sharp transitions and details between stored sections can be lost. No original constraints, construction order or design intent are inferred.

The survey allows up to 10,001 distinct heights and four million triangle interval visits. Fits use 2–17 regular sections and 4–48 points per polygon. A failed check raises an error. Unsupported cases include disconnected profiles, internal sealed cavities, openings at different floors, excessive genus and unsupported section transitions.

## Compare material coverage

```sh
python -m cadbench.loft19_eval --output runs/local/controls --native
python -m cadbench.loft19_eval --source runs/local/input.stl --axis z --sections 13 --sides 32 --output runs/local/comparison
python -m unittest tests.test_loft19
```

Without a source, the [synthetic benchmark](results/gen19/loft.json) exercises changing noncircular sections, a blind cavity, an offset through opening and rejection of a sealed cavity. With a source, the evaluator builds both methods in a common frame. Gen-18 uses its filled rotational envelope from 2,048 area-weighted samples, including its usual internal holdout. Gen-19 sees all input triangles. This comparison measures reconstruction pipelines with different inputs. It provides no evidence of language learning or performance on unseen design families.

Both STEP outputs are reopened and tessellated. Deterministic X scanlines integrate paired occupied intervals over a common YZ bounding box. Missing volume is source material absent from the reconstruction. Extra volume is reconstructed material outside the source, including filled cavities. Both fractions use estimated source volume, so extra material can exceed 100%. Intersection over union divides shared volume by the union. The synthetic report uses a 160 by 160 grid. File comparisons repeat at 320 by 320. These are numerical estimates. Thin walls can be undersampled and STEP tessellation adds error. Review both resolutions and the source volume before relying on a score.
