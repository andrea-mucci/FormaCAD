# Editable exterior fillets and chamfers

Add one finish sentence after the plate and feature measurements. It may come before or after trailing dimension relationships. These examples use a deterministic recognizer.

* Round the four outside vertical edges to radius 2 mm.
* Apply a 0.2 cm chamfer to all four vertical edges.
* Use a 2 mm fillet around the top perimeter.
* Bevel the lower outer edges with a 2 mm setback.

The three groups are the four vertical plate corners, the top perimeter and the bottom perimeter. A fillet takes a radius. A chamfer takes an equal setback on both adjoining faces. Select one group on a rectangular plate with at least one supported feature. Individual edges, hole rims, unequal chamfers, variable radii and multiple successive finishes are outside this grammar.

## What changes when edited

The request adds an independent millimetre parameter named `finish_size` and one operation descriptor. For example, the first sentence above contributes this fragment to the full request.

```json
{
  "parameters": {"finish_size": 2.0},
  "finish": {"kind": "fillet", "edges": "vertical", "size": "finish_size"}
}
```

The compiler finishes the blank before making the other features. This keeps the selection on the outside edges and leaves holes and bosses untouched. FreeCAD gets a native PartDesign fillet or chamfer driven by the Dimensions table. The generated CadQuery program selects edges on the blank and reads the same parameter. Both reimport paths reconstruct the finish and clearance checks from the saved intent and verify consistency with the actual operation graph.

FormaCAD checks that each requested edit leaves straight edges and, for a rim finish, a side wall. It conservatively tests each feature's bounding rectangle against the finished perimeter, including the projected envelope of inclined holes. A nearby round hole can be rejected even when its exact circular footprint would clear. Recheck edits made outside FormaCAD because standalone CAD tools do not enforce all these application checks.

## Geometry evidence

The [focused results](results/gen4/finish.json) cover two finish types and three edge groups on one through-hole layout. Each case changes the finish size, stock width and thickness together, and hole diameter in three separate edits from nominal. All 24 states matched in the native STEP export, reimported CadQuery graph and reimported FreeCAD graph. These controlled examples exercise the finish recognizer with the Gen-3 base parser. See the Gen-4 comparison for integrated language performance.

The export oracle checks analytic volume, including the integrated corner loss at the intersections of rim finishes. The additional reference builds the exterior from straight segments and quarter arcs, with perpendicular extrusions intersected for a top or bottom rim. It uses no edge finish operator. All paths share OCCT. A separate test reopens a FreeCAD part with chained dimension relationships, changes the finish size and a driving boss height, saves, and checks the resulting native shape and reimported graph.

Run from the project root after [FreeCAD setup](FREECAD.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m unittest -v tests.test_finish4
.venv/bin/python -m cadbench.finish4_eval runs/finish-check.json
```
