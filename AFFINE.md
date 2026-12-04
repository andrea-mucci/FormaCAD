# Editable affine dimensions

A derived dimension follows one named source. Multiplying the source by a fixed scale and adding a fixed offset gives the new value. The source can itself be derived. Editing an independent value updates every downstream use.

For example, let a pilot diameter equal half of a boss diameter and a pocket diameter equal half of that pilot diameter minus 1 mm. Raising the boss diameter from 36 to 40 mm changes the pilot from 18 to 20 mm and the pocket from 8 to 9 mm.

## Request format

Place independent dimensions in `parameters` and formulas in the optional `relations` object. Each feature refers to its driving dimensions by name. The following complete request also puts the boss and hole on opposite sides of the plate and derives the pocket depth from boss height.

```json
{
  "parameters": {"width": 180, "depth": 100, "thickness": 10, "outer": 36, "rise": 12},
  "relations": {
    "bore": {"source": "pilot", "scale": 0.5, "offset": -1},
    "pilot": {"source": "outer", "scale": 0.5, "offset": 0},
    "floor_depth": {"source": "rise", "scale": 0.5, "offset": 2},
    "other": {"source": "width", "scale": -0.25, "offset": 0}
  },
  "features": [
    {"kind": "boss", "x": "other", "y": 0, "x_from": "center", "y_from": "center", "mirror": "none", "diameter": "outer", "height": "rise"},
    {"kind": "hole", "x": "-other", "y": 0, "x_from": "center", "y_from": "center", "mirror": "none", "diameter": "pilot"},
    {"kind": "boss_pocket", "parent": 1, "x": 0, "y": 0, "x_from": "center", "y_from": "center", "mirror": "none", "diameter": "bore", "recess": "floor_depth"}
  ],
  "edits": [{"outer": 40}, {"rise": 8}, {"width": 200}]
}
```

Save the request as `runs/affine.json` and use a fresh destination.

```sh
.venv/bin/python -m cadbench.unified_geometry runs/affine.json --output runs/affine-example
```

Each edit starts from the nominal values. The exporter compares the CadQuery reconstruction and reopened FreeCAD STEP states to an independent workplane construction. The [tests](tests/test_affine.py) also check an explicitly dimensioned reference, chains, negative scale, angle units, profiles, invalid edits and reimport after saving a native dimension change.

## Validation and round trips

- The [relation evaluator](cadbench/affine.py) orders dependencies and rejects cycles, missing sources, duplicate ownership, zero scales and nonfinite values. The combined limit is 64 independent and derived names. All values and coefficients must lie within ±1000. Existing expression length, topology, angle and clearance limits apply.
- Stock dimensions remain independent. Scale is dimensionless. Source and target must use compatible units. Length offsets use millimetres. The structured backend also supports angular offsets in degrees. Text input may support a narrower vocabulary.
- Use `cadbench.unified_geometry.expand_parameters(request, edit)` to inspect resolved values. Use `compile_graph(request)` to validate geometry constraints. Only independent dimensions may appear in edits.
- FreeCAD expressions and emitted CadQuery arithmetic depend directly on the independent values. Edit the FreeCAD Dimensions properties or the Python parameter table. The original relationship chain is stored in project metadata and reconstructed on import. Rebuild from the structured request to change a formula. Plain STEP exports retain only geometry.
- Run the project checks again after manual changes. Standalone CAD editors can accept changes that violate project clearance rules. The backend supports single-source affine relationships. Multi-source sums, nonlinear expressions and general equation solving remain outside this implementation.
