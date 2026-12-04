# CadQuery source import

See [spatial operations](SPATIAL.md) for the newer spline, loft, sweep, rotated plane and fixed branch subsets. The limits below describe the earlier grammar.

The importer reads UTF-8 Python syntax and never runs the input program. It translates a limited set of workplane calls into editable primitives, profiles, revolutions, edge finishes and Boolean operations in millimetres. A successful translation alone cannot prove that the original script produces the same geometry. Supply an independently exported STEP or BREP reference for the original and each tested edit.

See [the mounting plate](examples/phase1/mounting_plate.py). Its hole pattern depends on `w`, `d` and `margin`. Changing `w` from 60 to 80 mm changes the horizontal spacing from 50 to 70 mm.

## Supported forms

- Import `cadquery` or `Workplane` from it, optionally with an alias. Use simple assignments, flat unpacking of constant numeric tuples and one terminal solid. An optional `show_object(part)` must refer to that solid.
- Assign numeric parameters and derived arithmetic with parentheses, unary signs and `+ - * /`. Named constants become parameters. Derived names expand into their dependencies. Literal feature sizes receive separate generated names such as `size1`. Equal numbers alone do not imply a design relation.
- Start on the default, XY or equivalent front plane. An empty plane may have a Z offset. Build boxes with optional centering, centred cylinders, or positive extrusions of mixed rectangular and circular profiles. The first contour must contain the remaining disjoint inner contours. Use relative `center` shifts and `pushPoints` to position them.
- Combine complete solids using `cut` or `union`. Translate solids made from boxes, cylinders and their Boolean combinations by XYZ triples. Translation is folded into the primitives.
- On supported stock with known height, use `faces(">Z").workplane()` for a blind or through hole. Place holes at the origin, at literal or named XY point lists, on a rectangular or polar array, or at the vertices of a centred construction rectangle. Standard through bores extend 1 mm beyond both ends.
- Cut rectangular or circular pockets from the top with negative `cutBlind` depth or use `cutThruAll`. Add a boss by extruding a profile from the top. A plain box can also anchor a workplane at its lower-left top vertex using `vertices("<XY").workplane(centerOption="CenterOfMass")`.
- Use `cboreHole` with separate shank diameter, recess diameter and recess depth. Apply `edges("|Z").fillet(r)` to rectangular stock with optional round bores. The compiler constructs the rounded outline from two strips and four cylinders, then reapplies the cuts. It conservatively requires bore rims to stay inside the rectangle inset by the fillet radius.
- Extrude a mirrored rectilinear half-profile using `polyline` or horizontal and vertical line calls followed by `mirrorY`. The path must start and end on the mirror axis, stay to its right, alternate edge directions and avoid self-intersection. The importer fills horizontal strips and joins them into an editable solid.
- Split supported rectangular stock at an inward offset from the positive Y face and retain the positive side with `split(keepTop=True)`.

## Curves, finishes and repeated features

- Build one closed path with `moveTo`, `lineTo`, horizontal or vertical segments, `polyline` at the start and `threePointArc`. End with `close()`. Three-point arcs retain coordinate expressions. `sagittaArc` and `radiusArc` need constant chord endpoints. The sagitta can vary, while the radius in `radiusArc` is fixed.
- Extrude a closed XY path in positive Z, or revolve a path or rectangle on XY or XZ through a positive angle up to 360 degrees. The revolution axis runs from local (0, 0) toward (0, 1), corresponding to world Y or Z respectively. For example, `cq.Workplane("XZ").rect(5, 12, False).revolve(180)` creates a half cylinder. Offset axes, shifted revolution frames and splines are outside this grammar.
- Use `edges().fillet(r)` or a single-distance `chamfer(d)`. Select all edges by omitting the selector. Supported selectors are `|Z` for straight vertical edges and `>Z` or `<Z` for edges with the highest or lowest centre. The rectangular stock shortcut above still applies. A positive, open-top shell on a plain box expands into rounded outer stock and an inner cut.
- On a top workplane use `rarray` with independent centring per axis, or `polarArray` with a start angle, sweep, count and optional fill and rotation flags. A full turn omits the duplicate endpoint. Rotated patterns require round features. The compiler expands positions into individual operations. Changing named spacing or radius moves them together. Counts and angular layout stay fixed.
- Drill `cskHole` with a fixed included angle. The importer revolves a section for each cutter. The taper must leave a shoulder. An explicit depth must extend past the cone tip.
- Extrude a regular inscribed polygon or cut through stock with one or more such polygons. The side count is fixed between 3 and 32.

The metadata fields `patterns` and `fixed_inputs` record array layout and named values consumed as constants. Change fixed values in the original source and import again. A name cannot drive both fixed and editable inputs.

Loops, helpers, imports of other dependencies, assemblies, arbitrary selectors and unsupported options are rejected. Keep pending profile construction on one uninterrupted chain. Intermediate variable assignments are supported, branching is rejected. Expanded arrays have fixed counts. Edits must remain within the supported geometry, including the original nesting of circular profiles.

The source graph stores topology checks for nesting, counterbore dimensions, fillet clearance, split position and mirrored coordinate ordering where applicable. The conversion pipeline reevaluates these checks for requested edits. Do not rely on standalone CAD files to enforce these guards. Revalidate new edits against independent references.

Metadata preserves comments, import aliases, call spans, parameter spans, generated names and graph node spans. Spans use Python AST conventions with one-based lines and zero-based UTF-8 byte columns. The end offset is exclusive. A translated primitive points to its translation call, and the call list retains the original construction.

Limits include 64 KiB of source, 4,096 tokens, 2,500 syntax nodes, depth 80, 512 characters per expanded expression, 32 hole positions per call and 256 intermediate features. Use reviewed inputs in this local pilot. These bounds provide no operating-system isolation.

## Reimport an emitted part

The second accepted form is the exact program structure written by the project’s CadQuery emitter. You can edit numeric literals in its `p` dictionary, save the file and import it again. The reader preserves names, arithmetic relationships, earlier solid references and the selected result. Generated feature IDs follow the script’s `s0`, `s1` naming.

The reader reconstructs the graph from syntax and compares the full syntax tree against a fresh emission. It permits comments, formatting differences and signed numeric parameter edits. It rejects extra statements, duplicate keys, arbitrary calls, modified display guards and changes outside the supported grammar. Advanced programs beginning with `CAD_GRAPH = ` carry explicit feature data. Their larger templates allow 256 KiB, 40,000 tokens and 24,000 syntax nodes. The depth cap still applies. Supply independent reference geometry again when checking an edited file.

Run the focused tests with `.venv/bin/python -m unittest tests.test_import_cq tests.test_cq_curves -v`.
