# Live sketch attachments and projected edges

## Result

The FreeCAD example `PartDesignExample.FCStd` moved from Grade B to Grade A on the tested edits. The previous reconstruction held each outline fixed. The new native PartDesign body contains a reversed pad, three pockets and four fully constrained sketches on the XY and XZ origin planes.

In FreeCAD, open the reconstructed file, select **Dimensions**, set **Param_Sketch_C9** from 35 to 36 mm and recompute. The outer arc grows. Its center moves from Y = 15 to Y = 16 mm. A circular pocket follows because its center has a coincidence constraint on the projected arc from `Sketch.Edge4`. The edited file also passed reimport after saving. Its rebuilt solid matched the stored edited solid.

## What the benchmark checked

| Check | Result for this source |
|---|---:|
| Independent edits | 14 of 14 drivers |
| Fully constrained sketches | 4 of 4 |
| Original constraints per state | 57 |
| Relations checked over the baseline and 14 edits | 855 |
| Driving sketch dimensions checked over those states | 165 |
| Reconstruction comparisons | 45 of 45 |
| Generated Python and native file reimport comparisons | 30 of 30 |
| Native edit repetitions, ten per driver | 140 of 140 |

Twelve edits changed the occupied solid. Two edits, `Sketch002_C29` and `Sketch002_C31`, changed sketch dimensions outside the stock. Both were checked for the expected datum change and unchanged solid. The source was reopened independently for every edit from a temporary copy verified against the pinned input hash.

## Implementation and boundaries

* The [reader](cadbench/live.py) extracts the original geometry order, construction flags, constraints, dimensions, principal-plane attachments and links to earlier sketch edges. It validates geometry indexes, identifiers and link direction before rebuilding. The supported subset uses unshifted origin planes, length-driven pads or pockets and through-all pockets.
* The [native writer](cadbench/live_fc.py) creates a new PartDesign body and links each sketch to its support. It rebuilds external projections and dimensional expressions. After reopening, the audit checks attachment mode, support, placement, projected edge identity, relation types, indexes, labels, dimensions and zero remaining degrees of freedom.
* Generated CadQuery programs for these designs require the project and FreeCAD Sketcher. The solver supplies local curves and placements. CadQuery constructs the solids and Boolean operations. Both paths use OCCT.
* The benchmark also checks a [separate generated two-sketch design](tests/test_live.py), including editing, saving and reading the result again. Without full independent evidence, that example remains Grade B.
* Unsupported attachment histories can still use the [saved profile reconstruction](ATTACHED_PLANES.md). The mixed-plane CAM example needs tracking of generated faces and pattern history. The sphere example needs tangent attachment references and offset expressions. The earlier dovetail has a collapsed boundary segment. All three remain Grade B.

Run `make sketch-benchmark` with the pinned source folders as described in [SPATIAL.md](SPATIAL.md). Inspect the PartDesignExample row in the resulting comparison, qualification and repeat reports. Run the focused regression with `.venv/bin/python -m unittest tests.test_live tests.test_solver_evidence`. Ordinary source extraction reads archive data. Native reference generation is limited to reviewed inputs. A reconstruction grade does not grant training or redistribution rights.
