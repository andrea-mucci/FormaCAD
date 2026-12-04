# Inclined holes and dependent boss cuts

The [unified geometry compiler](cadbench/unified_geometry.py) now accepts four more operation labels. They share the [plate coordinate system, edge anchors, reflections and edit format](UNIFIED_GEOMETRY.md). All dimensions are in millimetres except named tilt angles, which use degrees.

| Operation | Named size fields | Result |
| --- | --- | --- |
| `tilted_x` | diameter, angle | Rotate the downward drilling direction about global X. A positive angle moves the exit toward positive Y. |
| `tilted_y` | diameter, angle | Rotate the downward drilling direction about global Y. A positive angle moves the exit toward negative X. |
| `bored_boss` | diameter, height, bore | Add a circular boss and cut a concentric hole through the boss and plate. |
| `recessed_boss` | diameter, height, bore, recess | Add a circular boss and cut a blind concentric pocket down from its top. |

For both bosses, diameter is the outside diameter and bore is the inside diameter. The blind pocket can extend into the plate. Its depth stays fixed when boss height changes. The resulting wall and remaining floor must each exceed 0.01 mm.

## Placement under edits

An inclined hole's X and Y coordinates locate the **entry centre on the top face**. For thickness *t* and signed angle *a*, X rotation gives an exit displacement of (0, *t* tan *a*). Y rotation gives (−*t* tan *a*, 0). Reflection changes both the position and direction. The opposite copy therefore remains a geometric reflection after angle, thickness or anchor edits. Tilt can range from −45° to +45°, inclusive. Zero is vertical. A single parameter can drive several angles. It cannot also represent a length.

Clearance checks bound the whole inclined cut with a rectangle enclosing the entry and exit ellipses. The projected radius along the drift direction is the bore radius divided by cos *a*. The compiler applies the plate and neighbour clearances to this envelope on each checked edit. This can reject close placements that would clear geometrically. The inclined cuts are built before boss unions so that extended construction cylinders above the plate cannot cut unrelated raised features. This describes final geometry and does not check tool access or printability.

## Example

Save the following request as `runs/angles.json` in the project. Each edit is independent.

```json
{
  "parameters": {
    "width": 140, "depth": 90, "thickness": 12,
    "inset": 24, "tilt": 25, "hole": 6,
    "outside": 20, "rise": 8, "drop": 11
  },
  "features": [
    {
      "kind": "tilted_y", "x": "inset", "y": 0,
      "x_from": "left", "y_from": "center", "mirror": "x",
      "diameter": "hole", "angle": "tilt"
    },
    {
      "kind": "recessed_boss", "x": 0, "y": 0,
      "x_from": "center", "y_from": "center", "mirror": "none",
      "diameter": "outside", "height": "rise", "bore": "hole", "recess": "drop"
    }
  ],
  "edits": [{"tilt": -20}, {"hole": 8}, {"rise": 12, "width": 160}]
}
```

```sh
.venv/bin/python -m cadbench.unified_geometry runs/angles.json --output runs/angles-export
.venv/bin/python -m unittest tests.test_advanced_geometry -v
```

The exported FreeCAD document uses live expressions on cylinder dimensions and placements. Change the `Dimensions` properties to inspect the model. The generated CadQuery program exposes its parameters in `p`. Revalidate manual changes with the structured request and a fresh export, since the standalone CAD editors do not enforce the complete set of clearance guards.

The reference builds holes on oriented CadQuery planes and checks the analytic removed volume, including the factor 1/cos *a* for an inclined hole. Export compares reconstructed source and reopened FreeCAD STEP solids with the reference. Both paths use OCCT. Tests also probe interior points, reverse the tilt, resize linked holes, move the pocket floor and reimport an edited native file.

The supported dependencies are concentric cuts on cylindrical bosses, shared dimensions and placement expressions. Arbitrary attachment faces, compound rotations, free intersections and general assembly constraints remain outside this model.
