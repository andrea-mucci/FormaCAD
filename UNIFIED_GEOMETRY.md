# Editable geometry for the unified plate model

The neural parser proposes a structured request. The compiler checks its dimensions and builds a connected graph of editable solids. Review the proposed feature types, positions and parameter links before export. A geometrically valid plate can still misinterpret a prompt.

## Try a mixed plate

Save this as `runs/plate-request.json` in the project. The four mounting holes stay 12 mm from their respective edges when the stock grows. The horizontal slot shares their diameter as its width. Each edit starts from the original plate.

```json
{
  "parameters": {"width": 100, "depth": 70, "thickness": 8, "inset": 12, "bore": 6, "span": 24},
  "features": [
    {"kind": "hole", "x": "inset", "y": "inset", "x_from": "left", "y_from": "bottom", "mirror": "both", "diameter": "bore"},
    {"kind": "slot_x", "x": 0, "y": 0, "x_from": "center", "y_from": "center", "mirror": "none", "length": "span", "width": "bore"}
  ],
  "edits": [{"width": 120}, {"bore": 7}]
}
```

Run from the project root with the CAD environment and FreeCAD runtime configured.

```sh
.venv/bin/python -m cadbench.unified_geometry runs/plate-request.json --output runs/plate-export
.venv/bin/python -m unittest tests.test_unified_geometry -v
```

Choose a fresh export directory. Open `part.FCStd` in FreeCAD or edit the parameter dictionary in `part.py` for CadQuery. The nominal STEP file is `part.step`. Edited snapshots start at `edit-0.step`. A completed export writes `result.json` with per-state comparisons, hashes and kernel versions. A failed export may leave diagnostic files.

## Request contract

All lengths are in millimetres. The rectangular stock is centred on X and Y, with its bottom at Z = 0. Every feature starts on the stock's top face. Name each dimension in `parameters` and reuse the same name to keep values linked. Equal numbers with different names remain independently editable.

| Kind | Size references | Geometry |
| --- | --- | --- |
| hole | diameter | Round through opening |
| square | side | Axis-aligned through opening |
| slot_x, slot_y | length, width | Round-ended through slot, length measured tip to tip |
| pocket | diameter, recess | Round blind cut |
| boss | diameter, height | Raised cylinder |
| counterbore | diameter, mouth, recess | Through bore with a larger cylindrical seat |
| countersink | diameter, mouth, optional recess | Through bore with a tapered seat. Omitting recess maintains a 90° included angle under edits |

Every feature requires `x`, `y`, `x_from`, `y_from` and `mirror`. Coordinates accept a named parameter, its negation or literal zero. Distances from left, right, bottom or top run inward from the respective stock edge. Centre coordinates are signed. Reflection `x` copies the feature with the X coordinate negated, `y` negates Y, `both` creates all four combinations and `none` leaves the original only. Links, edge offsets and reflected placements remain expressions in the graph.

The compiler accepts 1–16 feature groups, up to 64 named parameters within ±1000 mm and up to 16 independent edits. Parameter names start with a lowercase ASCII letter and use lowercase letters, digits and underscores, up to 31 characters. Python keywords and unused parameters are rejected.

Lengths, remaining floors, slot straight sections and seat radius differences must exceed 0.01 mm. Clearance checks inflate each footprint by 0.005 mm on each side and inset the stock by 0.005 mm. Overlaps, touching envelopes and coincident copies fail. Slot envelopes use bounding rectangles, so close neighbours near rounded corners can be rejected conservatively. These checks do not establish printability or printer-specific wall thickness. Intersecting features such as a hole inside a boss are outside this version's scope.

## What export verifies

1. The compiler validates the nominal graph and each requested edit. It detects unchanged placement sets, including reflected copies swapping positions.
2. A separate CadQuery workplane construction resolves numeric locations and checks single-solid validity and analytic volume. The exporter statically reimports its generated CadQuery source and compares each rebuilt solid against that reference. The existing source importer's complexity limits still apply.
3. A headless FreeCAD process creates and reopens the native document, changes its parameters and exports STEP states. Slots use constrained extruded outlines. Recessed through holes use constrained revolved sections. Other features use driven box or cylinder primitives.
4. The verifier compares STEP geometry to the graph and workplane reference, checks native sketch constraints, and rejects edits without a measurable geometric change. Both CAD paths use OCCT. Their constructions differ, but they are not independent kernels.

Run validation again after changing values manually. The recorded checks cover only the requested states.

## Transfer to historical prompts

Run `.venv/bin/python -m cadbench.unified_transfer --jobs 4 --output runs/unified-transfer` to repeat the comparison. The saved [summary](results/unified/transfer.json) pins the source data, parser and checkpoint by hash. The [individual outcomes](results/unified/transfer.jsonl) retain every refusal, warning, mapped edit and geometry failure where applicable.

| Frozen prompt set | Total | Unified returned a design | Unified matched both states | Recorded specialist matched both |
| --- | ---: | ---: | ---: | ---: |
| Position Plus | 144 | 144 | 141 | 140 |
| Seat | 96 | 96 | 90 | 66 |
| Relative Plus | 88 | 79 | 73 | 85 |
| Total | 328 | 319 | 304 | 291 |

Each original prompt goes directly to the unified parser without reordering, rewriting or specialist fallback. For a returned design, the evaluator applies the historical edit to the parameter bound to the same mention in the prompt. Shared dimensions use their first defining mention. The original family's workplane reference supplies nominal and edited target geometry. A pass requires both shapes to match. Specialist counts come from their saved evaluations. This comparison does not rerun FreeCAD or assess exact design history.

The retrained parser rejected nine prompts and returned 15 designs that failed the paired check. On the 40 separate-author prompts labelled `fresh`, it matched 31, compared with 33 for the specialists. These historical prompts were reused for development. Generalization to new authors remains unmeasured.

The [first shared checkpoint](results/unified/baseline/transfer.json) required the plate first and matched only 17 historical cases. The revised model uses additional training clauses and can identify the plate anywhere in the request. The [main guide](UNIFIED.md) compares both runs.
