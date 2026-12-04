# Editable counterbores and countersinks

See the [newer release](FEATURES.md) for neural machining, edge-relative placement and the current default models. This page describes the earlier implementation.

Open the [FreeCAD plate](results/machining/part.FCStd), select **Dimensions**, change **Param_bore** from 6 to 8 mm and recompute. All five through holes widen. The two lower outer seats keep their 90° included angle, so their recesses become 1 mm shallower. The central seat keeps its depth and changes angle. The upper pair retains flat shoulders. Compare with [the edited STEP](results/machining/edit-1.step).

The [compiler](cadbench/machining.py) uses structured input. These operations are separate from the neural language benchmark. The [example](results/machining/request.json) produces a centered rectangular plate with five independently placed cut tools. Each tool is a full revolution of an expression-driven XZ section. The example has five fully constrained sketches and 108 constraints in total.

## Create a plate

After [setup](README.md), run from the project root with a fresh output path.

```sh
.venv/bin/python -m cadbench.machining results/machining/request.json --output runs/seats
.venv/bin/python -m unittest tests.test_machining -v
```

Copy the request and change the named dimensions. Width runs along X, depth along Y and thickness along Z. Stock starts at Z = 0. All lengths use millimetres. Holes open on the top face and pass through the plate.

| Input | Meaning |
|---|---|
| parameters | Include width, depth and thickness. Use up to 64 named values in the range −1000 to 1000. Use lowercase names as in the example. Every parameter must be used. |
| holes | One to 16 openings. Each requires kind, x, y, diameter and mouth. Coordinates accept zero, a named parameter or its negation. Reuse names to link features. |
| diameter and mouth | Names of the through diameter and larger top diameter. |
| counterbore | Supply a named recess depth to create a flat shoulder. |
| countersink | Omit recess for a fixed 90° included angle. Supply a named recess depth for a depth-driven taper. The included angle then equals twice the arctangent of the radial difference divided by the depth. |
| edits | Up to 16 independent parameter changes. Each starts from the original state. |

The compiler requires positive dimensions over 0.01 mm, more than 0.01 mm of radial increase and more than 0.01 mm of straight bore below the recess. Mouths must clear one another and stock edges by more than 0.01 mm. These are geometric guards. Revalidate manual changes in FreeCAD or in the [generated CadQuery program](results/machining/part.py), where the full input guards are unavailable.

## Verification

The [native report](results/machining/native.json) identifies the sketches and feature expressions' parameter names. The [comparison record](results/machining/result.json) includes hashes, volumes and shape differences. Each reference is built independently using CadQuery drilling operations with an analytic volume check. The exporter compares that reference against the revolved sections and against STEP from each reopened, recomputed FreeCAD state. Shape comparisons check placement even when the volume stays unchanged.

| Verified state | Change |
|---|---|
| [Original](results/machining/part.step) | 100 × 62 × 12 mm plate |
| [Spacing](results/machining/edit-0.step) | Four outer openings move 6 mm toward the centerline |
| [Bore](results/machining/edit-1.step) | Shared diameter increases to 8 mm |
| [Shoulder](results/machining/edit-2.step) | Both flat recesses deepen to 6 mm |
| [Taper](results/machining/edit-3.step) | Central recess deepens to 5 mm |
| [Stock](results/machining/edit-4.step) | Thickness increases to 16 mm and all seats follow the top face |

All six states passed. The tests also reimport a smaller fixture from both editable formats and compare three independent edits. Both construction paths share OCCT. The checks establish geometric agreement for the tested states. Tool access, fits, printability, tolerances and physical performance remain untested.
