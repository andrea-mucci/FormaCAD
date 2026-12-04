# Mixed FreeCAD histories

A single solid can depend on several independent PartDesign sketches, a mirrored copy of a feature and a Part Boolean that joins the results. The [mixed reader](cadbench/mixed.py) follows links across those branches. The [native writer](cadbench/mixed_fc.py) builds editable Part features and Sketcher profiles. The emitted CadQuery program uses the project's spatial builder, so keep the project on the Python import path.

## What can be recovered

* The reader resolves one terminal feature by dependency order. It rejects missing operands, cycles, disconnected solids, unused profiles and inconsistent Body tips. A shared input is built once. Changing its exposed dimension also changes consumers such as a mirror.
* Box and cylinder dimensions, saved placements and supported Pad and Pocket lengths feed the model. Sketch curves remain on their saved frames. Full revolutions and subtractive grooves use radial profiles of lines and arcs. The source axis and center fix the turn.
* Fuse and MultiFuse preserve their operands. A Cut keeps the order of stock and tool. A mirror uses the saved point and normal. Compound groups its children without fusing them. Intermediate tools may contain multiple solids. The final reconstruction must still pass the usual one-solid checks, including rejection of stray geometry.
* Selected fillets and equal-size chamfers reuse the edge mapper. The reader also handles the older binary Part edge list when its length, positive indices and constant sizes check out. An ambiguous edge selection fails.
* A saved planar wire can supply a profile from a Part::Part2DObjectPython object. The reader accepts one closed XY wire of 2–256 straight or circular edges at identity placement. It walks the oriented edges, stores endpoints and arc midpoints, and builds a new sketch. It never executes the proxy. This lets the importer reconstruct downstream operations on complex outlines, including some sprockets. Tooth count and pitch relationships remain unknown.

## Limits and interpretation

This route has a **Grade B ceiling**. It uses the terminal stored solid only as the comparison reference. The geometry of an earlier feature can supply finish selections or a conservative cutting length for a through pocket. That length is fixed after import. Large changes can outgrow it. Saved profiles, placements and finish sizes are fixed, and spreadsheet expressions are recorded as metadata. A change to a reconstructed length need not reproduce what the original solver would do.

Part and Body containers and Part Boolean results must have identity placements on this route. Unsupported features, opaque solid proxies and disconnected assemblies remain excluded. A successful geometry-only transfer of such an assembly is reported separately. Large profiles can take minutes for independent reconstruction, STEP transfer and Boolean comparisons. A timeout supplies no positive evidence.

## Verification

Run from the project root after setup.

```sh
.venv/bin/python -m unittest tests.test_mixed -v
.venv/bin/python -m cadbench.phase1 path/to/design.FCStd --output runs/mixed-example --timeout 900
```

The first integration fixture combines a boss, its mirror and a plate using MultiFuse. A compound of two cylindrical tools cuts the holes. Both nominal geometry and an increased boss height must match an independent workplane construction after reimporting each output. The second fixture uses a saved square wire, a Pad and a Groove. A reference built from two plates and a cylindrical waist verifies nominal and changed heights. Negative tests cover open dependencies, invalid graph structure and unsupported wire inputs.

For a successful local conversion, inspect the numbered folder's design.json for the operation order, frozen through extents and cached profile names. Open native/part.FCStd and edit Dimensions. Recompute and verify any intended changes against a trusted reference. No training permission follows from reconstruction.
