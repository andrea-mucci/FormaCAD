# Compound rotations and boss-local cuts

The shared [plate compiler](cadbench/unified_geometry.py) supports three additional operations. All distances are millimetres and both rotation parameters use degrees. Existing [edge anchor and reflection conventions](UNIFIED_GEOMETRY.md) still apply.

| Kind | Placement | Size and dependency |
| --- | --- | --- |
| `compound` | Entry centre on the plate top. Rotate the downward axis about global X by `angle`, then about global Y by `tilt`. | `diameter`, `angle`, `tilt` |
| `boss_hole` | Local X and Y measured from the centre of a named boss top. | `diameter`, `parent`. Cut through both boss and plate. |
| `boss_pocket` | Same local placement. | `diameter`, `parent`, `recess`. Measure depth down from the moving boss top. |

## Compound direction

Each angle may vary independently from −35° to +35°, including zero. Let *a* be the X rotation, *b* the Y rotation and *t* the stock thickness. After rotation the drill points along (−cos *a* sin *b*, sin *a*, −cos *a* cos *b*). The exit shifts from the entry by (*t u*, *t v*), where *u* = −tan *b* and *v* = tan *a* / cos *b*. Rotation order matters. Reflecting X reverses *b*, and reflecting Y reverses *a*.

For radius *r*, the horizontal opening has projected half-width *r* √(1 + *u*²) and half-depth *r* √(1 + *v*²). The compiler bounds the entire cut by the rectangle enclosing both openings and checks this against the plate and neighbours. This conservative check may reject nearby shapes with disjoint solids. The independent workplane construction checks analytic removed volume π *r*² *t* / (cos *a* cos *b*).

## Parent references

`parent` is a one-based index in the full feature list, excluding stock. It must identify an earlier plain `boss`. An intervening operation does not break a link. Every child uses `x_from` and `y_from` set to `center`, and `mirror` set to `none`. The parent supplies the local origin and all reflections. For example, reflecting a parent centred at X = −50 mm with a child at local X = +7 mm gives child centres at −43 and +43 mm. Each Y offset follows the analogous rule.

Multiple children may share one boss. Wall, sibling and blind floor clearances must exceed 0.01 mm. A blind recess may extend into the plate. Arbitrary face selection, attachments to other parent types, rotations of the parent frame and angled child cuts remain outside this contract.

## Editable example

Save the JSON below as `runs/frame.json`. The pocket and hole attach to the first feature even though a compound hole intervenes. The two child centres move together with the parent and remain on opposite sides when their shared offset changes.

```json
{
  "parameters": {
    "width": 180, "depth": 140, "thickness": 16,
    "inset": 30, "row": 15, "outer": 34, "height": 12,
    "offset": 7, "bore": 6, "recess": 9,
    "entry": 34, "angle": 20, "tilt": -25
  },
  "features": [
    {"kind": "boss", "x": "inset", "y": "row", "x_from": "left", "y_from": "center", "mirror": "x", "diameter": "outer", "height": "height"},
    {"kind": "compound", "x": 0, "y": "entry", "x_from": "center", "y_from": "center", "mirror": "y", "diameter": "bore", "angle": "angle", "tilt": "tilt"},
    {"kind": "boss_hole", "parent": 1, "x": "offset", "y": 0, "x_from": "center", "y_from": "center", "mirror": "none", "diameter": "bore"},
    {"kind": "boss_pocket", "parent": 1, "x": "-offset", "y": 0, "x_from": "center", "y_from": "center", "mirror": "none", "diameter": "bore", "recess": "recess"}
  ],
  "edits": [{"angle": -20, "tilt": 15}, {"height": 6, "width": 200, "offset": 8}, {"thickness": 21, "bore": 8}]
}
```

Run from the project root with a fresh export directory.

```sh
.venv/bin/python -m cadbench.unified_geometry runs/frame.json --output runs/frame-part
.venv/bin/python -m unittest tests.test_frame_geometry -v
```

The compiler lowers the attachment into expressions for child centres, heights and floors. FreeCAD uses live dimensions and composed rotations. CadQuery applies two ordered rotations before translation. Both exports retain the explicit feature list for these new operations. On reimport, the project reconstructs the guards and checks the stored feature list against the solid graph. Recovered frame graphs retain original parameter names even though the FreeCAD Dimensions object prefixes them with `Param_`.

Run the project checks again after manual edits. Native CAD applications can recompute a shape without enforcing the project's clearance policy. The checks cover geometry and dependency behaviour, with both construction paths using OCCT.
