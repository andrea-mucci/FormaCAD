# Editable hole and slot placement

Open the [FreeCAD example](results/placement/part.FCStd). In **Dimensions**, change **Param_offset_x** from 34 to 29 mm and recompute. The four horizontal slots move 5 mm inward on each side. The off-center hole stays in place. The volume stays constant. Compare with [the changed STEP](results/placement/edit-0.step).

This extension takes [structured dimensions and feature locations](results/placement/request.json). The language model does not predict the new operations. The example and its tests remain separate from language benchmark scores.

## Run the example

From the project root after [setup](README.md), choose a fresh output folder.

```sh
.venv/bin/python -m cadbench.placement results/placement/request.json --output runs/placement
.venv/bin/python -m unittest tests.test_placement -v
```

The [compiler](cadbench/placement.py) creates a fully constrained line-and-arc sketch, a native Part extrusion, a [CadQuery program](results/placement/part.py) and STEP files. Shared dimensions drive the sketch through expressions. To try another layout, copy the request and adjust these fields.

| Field | Meaning |
|---|---|
| parameters | Up to 64 named millimetre values from −1000 to 1000. Use lowercase names starting with a letter, at most 31 characters, with digits and underscores allowed. Avoid Python keywords. Every parameter must be used. |
| width, depth, thickness | Required parameter names. Rectangular stock spans X and Y symmetrically around zero, with its bottom at Z = 0. |
| openings | One to 16 through openings. Each center coordinate x or y accepts a parameter name, its negation or numeric zero. Reuse names to tie openings together. Give them different names to move independently. |
| hole | Supply a diameter parameter name. |
| slot_x or slot_y | Supply length and width parameter names. Length is the full end-to-end span along the chosen axis. The ends are semicircles of diameter equal to the slot width. |
| edits | Optional list of up to 16 parameter patches, each applied to the original document independently. Each must change the resulting geometry. |

Lengths must exceed 0.01 mm. Slots must be longer than their width by more than 0.01 mm. The compiler checks separation from other openings and stock edges with a 0.01 mm clearance allowance. It conservatively treats each slot as a rectangle for this check, so it can reject placements near a curved end. These guards run during compilation. Recheck changes made directly in FreeCAD or the emitted script.

## Verified example

The [native document](results/placement/native.json) contains one fully constrained sketch with 118 constraints. All five [measured states](results/placement/result.json) passed on FreeCAD 1.1.4.

| State | Independent change |
|---|---|
| [Original](results/placement/part.step) | Four 20 × 7 mm slots and a 12 mm hole |
| [X spacing](results/placement/edit-0.step) | Half spacing decreases from 34 to 29 mm |
| [Y spacing](results/placement/edit-1.step) | Half spacing decreases from 23 to 17 mm |
| [Slot length](results/placement/edit-2.step) | All four slots lengthen to 24 mm |
| [Hole location](results/placement/edit-3.step) | Center moves from (−5, 3) to (6, −4) mm |

For each state, a second construction cuts holes and CadQuery slot profiles through solid stock and checks analytical volume. The exporter compares this shape against the sketch extrusion and against STEP from the reopened and recomputed native document. Spatial comparisons matter because moving a hole or slot can preserve volume. Both implementations share the OCCT geometry kernel. These checks cover the tested edits only and make no manufacturing claim.
