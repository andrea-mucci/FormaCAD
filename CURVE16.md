# Editable arch supports

Gen-16 accepts a small family of curved mounting supports. A semicircular crown or two quarter-circle shoulders meet straight legs tangentially. Each leg ends in an outward foot with a centered through bore. The two profiles share mounting dimensions, so you can change the curvature while preserving the mounting pitch.

The parser uses named dimensions and checked expressions. This route is deterministic. Arbitrary splines, freeform surface generation, load capacity, print orientation and hardware clearance are outside this benchmark.

## Try both profiles

Use the [project environment](README.md#run-locally) with [FreeCAD configured](FREECAD.md). Each export needs a fresh directory.

```sh
py=.venv/bin/python
part=$(cat examples/curve16.txt)
"$py" -m cadbench.curve16 "$part" --edit span=52 --output runs/arch16
"$py" -m cadbench.curve16 "$part, radius 14 mm" --edit radius=9 --output runs/bridge16
```

Open review.html for the elevation, plan and dimensions. Edit the Dimensions variable set in part.FCStd, or change the independent values in part.py and run it with CadQuery. The STEP files contain the baseline and separate edit trials. Each CLI edit starts from the same baseline. Revalidate geometry whenever you change dimensions outside FormaCAD.

## Dimensions

The mounting plane is Z = 0. X spans the opening. Both bores lie at Y = 0. Use comma, semicolon or newline separators and explicit mm, cm or inch units per field. The inch spellings are `in` and `inches`. The CLI edit flags use millimeters.

| Field | Meaning |
|---|---|
| span | Clear distance between the inner leg faces |
| rise | Height to the underside of the crown above the mounting plane |
| wall | Uniform rib thickness through both legs and bends |
| width | Front-to-back extrusion distance |
| foot | Extension beyond each outer leg face |
| base | Foot thickness above the mounting plane |
| bore | Diameter of each mounting hole |
| radius | Optional inner shoulder radius |

Omitting radius gives a semicircle with inner radius equal to half the span. Supplying radius produces a straight bridge of length `span - 2 × radius` between the shoulders. This length must be at least 0.1 mm. The spring height, where each leg meets its bend, is `rise - inner radius`. It must exceed the base thickness by at least 0.1 mm. Each bore needs 0.1 mm of material around it. The center pitch is `span + 2 × wall + foot`. These are geometric guards. Determine appropriate material margins and fastener clearances separately.

The request API accepts the project's [affine relations](AFFINE.md). Remove a derived key from parameters and define its source, scale and offset, or a weighted sum, under relations. Width remains independent. Relations persist as FreeCAD expressions and standalone CadQuery arithmetic. Only independent dimensions can be edited.

## Verification

The CadQuery path extrudes a closed line-and-arc profile and cuts the bores. The FreeCAD path builds cylinder sectors, legs, feet and bores with native Boolean features. It reopens the saved document for every trial and checks the recomputed dimensions. Each STEP result is compared with CadQuery through OCCT. Separate analytic checks cover the expected volume, bounds, cylinder radii and spatial axes. Both CAD paths use OCCT, so agreement alone cannot rule out shared kernel errors.

The [recorded run](results/gen16/curves.json) covers eight generated supports and 60 edits. Four designs use a semicircle and four use a flat bridge. Four include structured links supplied after parsing. Each independent parameter is perturbed separately and one additional trial changes span and rise together. The benchmark also runs its own generated CadQuery source and compares every state. It does not execute contributed code. These controlled examples test parametric construction and persistence. They do not demonstrate learning of curve families from arbitrary descriptions.

```sh
"$py" -m unittest tests.test_curve16 -v
"$py" -m cadbench.curve16_eval --output runs/curve16-eval
```
