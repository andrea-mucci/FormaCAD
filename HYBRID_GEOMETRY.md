# Geometry for the hybrid model

The [compiler and reference builder](cadbench/hybrid_geometry.py) accept an ordered list of operation names and dimension references, plus a separate list of lengths in millimeters. An operation can refer to any existing slot. Reusing a slot ties the dimensions together. Equal numbers in separate slots remain independently editable.

## Recipe language

Choose one stock, then at most one feature from each subsequent row, in order. Both stocks are centered in XY and extend upward from Z = 0. A disk uses its diameter as both width and depth. Positive features start on the stock's top face.

| Region | Operation and arguments | Geometry |
|---|---|---|
| Stock | `plate width depth height` or `disk diameter height` | Rectangular or cylindrical stock |
| Center | `bore diameter`, `square side`, `boss diameter height` or `pocket diameter depth` | Through opening, square through opening, raised cylinder or blind circular recess |
| Axial pair | `xholes diameter`, `yholes diameter`, `xposts diameter height` or `yposts diameter height` | Through holes or raised posts at ±width/4 on X or ±depth/4 on Y |
| Four corners | `corners diameter` or `studs diameter height` | Through holes or raised posts at all combinations of ±width/4 and ±depth/4 |

There are 150 operation combinations including bare stock. This count describes the grammar. Some combinations are related by rotation and many dimensions yield the same topology.

For example, this plate has a central bore and four corner holes driven by the same diameter. Increasing the width moves the two posts and the four corner holes along X. The changes below preserve the relationship between the five hole diameters.

```python
from cadbench.hybrid_geometry import compile_graph, oracle
from cadbench.design import build, compare_shapes

tokens = "plate @0 @1 @2 bore @3 xposts @4 @5 corners @3".split()
values = [80, 60, 10, 6, 8, 4]
graph = compile_graph(tokens, values)
nominal, program = build(graph)
assert compare_shapes(oracle(tokens, values), nominal)["ok"]

changed, _ = build(graph, {"p0": 96, "p3": 7})
assert compare_shapes(oracle(tokens, [96, 60, 10, 7, 8, 4]), changed)["ok"]
```

## Acceptance and limits

The compiler accepts up to nine numeric slots from 0.1 through 1,000 mm. All slots must be used. Only fixed operations and exact references from `@0` to `@8` are accepted. Parameter expressions come from the compiler. Text supplied by a model never becomes executable code in this path.

The compiler rejects features outside the stock and intersecting or touching footprints. It shrinks the stock outline and expands each feature by 0.005 mm per side before checking containment and separation. This leaves a clearance above 0.01 mm, with a conservative margin around square corners. A blind recess must retain more than 0.01 mm of material below it. These are geometric separation checks. Printer-specific wall requirements, fit, strength and support needs require separate analysis.

The generated graph uses box and cylinder primitives joined by individual cuts or unions. Dimension expressions drive offsets, thicknesses and feature centers. Graph-level edit checks run when resolving the graph. Standalone exports retain arithmetic relationships but may accept out-of-domain edits. Revalidate after editing.

The reference builder instead extrudes a perforated planar section, subtracts the blind recess if present and joins all posts in a batch. It computes coordinates independently of the graph's expressions. Every reference must contain one valid solid and match a separate analytical volume calculation within relative tolerance 1e-8. Both builders share the recipe parser and OCCT. Their agreement checks the requested recipe. Whether the recipe itself expresses the user's intent requires an independent target or human review.

## Regression checks

The [tests](tests/test_hybrid_geometry.py) compile all operation combinations and exercise shared controls, slot permutations, invalid references, overlaps, blind cuts and a deliberately wrong hole axis with unchanged volume. The full geometric sweep below passed all 150 representative comparisons, one per operation combination. These fixtures are independent of the language model.

```sh
.venv/bin/python -m unittest tests.test_hybrid_geometry -v
.venv/bin/python - <<'PY'
from tests.test_hybrid_geometry import representative_recipes
from cadbench.hybrid_geometry import compile_graph, oracle
from cadbench.design import build, compare_shapes

count = 0
for tokens, values in representative_recipes():
    solid, _ = build(compile_graph(tokens, values))
    check = compare_shapes(oracle(tokens, values), solid)
    if not check["ok"]:
        raise ValueError((tokens, check))
    count += 1
print(count, "matching solids")
PY
```
