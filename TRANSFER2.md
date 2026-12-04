# Transfer to published CAD examples

The [transfer results](results/gen2/transfer.json) compare model proposals with seven
existing CAD files. Six fit the plate grammar. The seventh, CadQuery Ex003, requires
outside fillets. It stays in the overall denominator as a check on unsupported requests.

## Results

| Parser | All nominal solids | Independent edits | Designs passing all three states |
| --- | ---: | ---: | ---: |
| Gen-1 | 6/7 | 12/14 | 6/7 |
| Gen-2 generated operations | 6/7 | 12/14 | 6/7 |
| Gen-2 hybrid | 6/7 | 12/14 | 6/7 |

All three matched the six in-scope examples and both edits to each. They all rejected
Ex003 with a generic sentence grouping error that did not identify the unsupported fillet. This narrow
test shows parity, with no measured improvement over Gen-1. The nine-hole fixture
tests a longer sequence. The blind pocket tests a fixed floor when stock thickness
changes. Two tutorials share the same center-hole topology at different scales.

These are selected importer development fixtures. Their prompts were written for
this check using familiar controlled phrasing. They were excluded from this training
run. This is a check of geometric transfer under supplied dimensions. It cannot
estimate coverage of arbitrary designs, original user prose, or industrial assemblies.
Matching three solids also leaves untested design intent, sketch history and other edits.

## Procedure

1. Verify each source hash and import the design statically. No original Python file
   runs. Read the stored nominal FreeCAD solids directly from their documents.
2. Rebuild nominal geometry and two independent source edits. Require agreement
   with the stored FreeCAD nominal solids and separately transcribed reference
   constructions for every other state. See `compare_coverage.sketch_edits`,
   `fc_references`, `upstream_pilot` and `cq_references`. Edited references are
   constructed with OCCT or CadQuery. This run does not open the source documents
   in FreeCAD or apply native sketch edits.
3. Translate each reference so the stock is centered in XY and its bottom is at
   zero. Preserve scale and orientation. Never register a prediction to the target.
4. Present only text to each parser. Score its selected proposal without answering
   review questions or choosing among alternatives. For each edit, update the
   predicted parameter bound to a predetermined measurement in the prompt
   (zero-based index). Convert the cylinder radius edit to diameter. Each edit
   starts from the same nominal prediction.
5. Check valid single solids, absolute bounds, cylinder positions and radii, and
   symmetric Boolean volume difference at relative tolerance 1e-6. A rejection,
   failed build or inconclusive comparison earns no geometry credit. The report
   distinguishes a rejected prompt from a returned proposal that failed comparison.

During fixture review the first description of Ex003 omitted its fillets. The
published test requests them explicitly and retains the entire original solid as its target.
The other six descriptions were unchanged. No model was retrained for this check.

## Reproduce

Use the project environment and Gen-1 and Gen-2 weights. Put copies or symlinks
of the seven files named in [the hash list](cadbench/transfer2_sources.json) in one
directory. Find their paths in [the inventory](results/sources/inventory.jsonl).
The three FreeCAD CAM fixtures come from Snap revision 2904. The four CadQuery
tutorials come from the [v2.8.0 examples](https://github.com/CadQuery/cadquery/tree/fb4c6d41863aee270c46ab64397f0d2675e74be0/examples).
The original files remain external and require separate license review for reuse.

```sh
uv run python -m cadbench.transfer2 --sources /path/to/seven-files --output runs/gen2/transfer.json
```
