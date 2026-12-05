# Static FreeCAD recovery

Use this offline reader on a locally reviewed FCStd document. Check permission and provenance first. The output can contain private labels, spreadsheet text, formulas and reference names. Keep it with the original source and its rights evidence. This command does not approve training, release or publication.

## Inspect and edit

```sh
umask 077
python -m cadbench.native18 inspect runs/local/part.FCStd --output runs/local/graph.json
python -m cadbench.native18 edit runs/local/part.FCStd --set Sheet.Depth=6mm --output runs/local/edit.json
python -m unittest tests.test_native18
```

Use fresh destinations. Substitute actual internal object names and cell aliases from the graph. Multiple `--set` options apply together. A changed quantity must retain its dimension. The source file remains unchanged.

The reader checks the archive using the [inventory limits](INVENTORY16.md) and reads only the document XML for graph recovery. It never opens the source in FreeCAD, runs macros, loads stored Python objects, follows external links or executes native expressions. Unsupported document layouts may fail or yield partial graphs. Inspect the recovered fields before use.

- Objects retain declared types, selected stored scalar and placement properties, sketch geometry trees, external geometry entries, original constraint attributes, cells and expressions. Constraint type codes and endpoint indices retain the source convention.
- Links record recognized link properties in document order, including body groups, tips, profiles, supports and subelement details when serialized in those properties. A resolved target means its name exists locally. Cycles in ownership and references are possible. No topological naming repair or external document resolution occurs.
- Formulas include numeric cells and expression bindings. Aliases map named cells and constraints to canonical paths. The arithmetic interpreter accepts numeric literals, mm, cm, m, in, simple local or object-qualified references, parentheses, unary signs, addition, subtraction, multiplication, division and square roots. Quantities track scalar, length and area. Unsupported syntax and missing or cyclic dependencies remain unresolved. Text cells are retained without interpretation.
- Baseline values are compared with available cached numeric fields. A matching number checks that field only. Edited values show arithmetic propagation, including changed targets. Stored coordinates and caches remain the original snapshot. Unsupported formulas and unrecognized references can prevent complete propagation.

## Rebuild one independent pad

```sh
python -m cadbench.native18 pad runs/local/part.FCStd --feature Pad --set Sheet.Depth=6mm --output runs/local/pad
python -m cadbench.native18_pad runs/local/pad/recipe.json --length 8 --output runs/local/thicker
```

Select a straight, one-sided forward length pad with one complete closed sketch loop. Supported profile elements are planar line segments, circles and positive-Z circular arcs. Construction elements are omitted. A spreadsheet-driven length must resolve and agree with its stored baseline. The first command rejects detected edits affecting the sketch. The second command directly overrides extrusion length in millimetres on the saved profile.

The generated recipe and STEP file describe the independent extrusion in local sketch coordinates. The profile is fixed at its stored solved geometry. Body placement, subsequent features, sketch solving, holes, multiple loops, taper and Boolean history are outside this reconstruction. An exported pad does not certify the original design. The importer checks wire closure, face and solid validity, volume against area times length and volume after STEP reimport. These checks use OCCT on newly constructed geometry. Use a separate restricted environment for untrusted inputs, especially when invoking geometry libraries.

The graph is capped at 2,048 objects and 8,192 formula targets. Expressions have token, recursion and magnitude limits. Profile reconstruction accepts up to 256 stored geometry entries. Partial recovery is intended for review, dependency experiments and narrowly scoped editable examples.
