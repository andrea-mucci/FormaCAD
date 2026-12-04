# Multi-source editable dimensions

A Gen-2 dimension can track a weighted sum of two to eight other dimensions, plus a constant. For example, a through-hole can stay midway between two bosses. A pocket on a boss can then use both the hole diameter and the plate thickness. The relationship remains live after edits in the generated FreeCAD and CadQuery models.

## Describe a relationship

Specify each nominal dimension in the original operation sentences. Append one relationship per sentence, in target feature order. Number the features from one, excluding stock. These four sentences work together in the [first example](results/gen2/constraints.json).

- Set feature 3 x to the midpoint between feature 1 x and feature 2 x.
- Set feature 3 diameter to half of feature 1 height plus 1/4 times feature 2 height minus 1 mm.
- Set feature 4 diameter to feature 3 diameter minus half of plate thickness plus 4 mm.
- Set feature 4 recess to the average of parent height and plate thickness minus 2 mm.

The first two features are round bosses at X = −48 and +48 mm with heights 12 and 8 mm. The plate is 10 mm thick. The third feature starts at X = 0 with a diameter of 7 mm. The fourth is a pocket on the first boss, 6 mm across and 9 mm deep. Raising that boss to 14 mm increases the through-hole diameter to 8 mm, the pocket diameter to 7 mm and its depth to 10 mm.

The [controlled language parser](cadbench/constraints2.py) handles these expressions deterministically. Use explicit named fields on earlier features, the plate or an attached parent. Two-term shorthand includes midpoint, average, mean, sum and difference. Difference subtracts the second value from the first. Longer expressions accept plus or minus between terms, optional decimal or fractional factors followed by “times”, and one trailing offset with units. Length offsets support mm, cm and in. Angular offsets support degrees. Coordinate fields refer to their stored signed dimensions in their own reference frames. A midpoint between two edge insets is an average of insets. Use consistently centered coordinates when a spatial midpoint is intended.

## Structured representation

Remove a derived name from the independent parameters, leave its feature reference in place, and add a relation. This example fragment gives the horizontal coordinate as a weighted average with no offset.

```json
{
  "relations": {
    "f3_x": {
      "terms": [
        {"source": "f1_x", "scale": 0.5},
        {"source": "f2_x", "scale": 0.5}
      ],
      "offset": 0
    }
  }
}
```

The [single-source representation](AFFINE.md) remains valid. Either form can depend on earlier derived values. The compiler checks the dependency graph, evaluates it in source order and emits arithmetic over the independent dimensions. It preserves the original links for reimport. Editing a source changes all dependent expressions. Plain STEP retains only a geometry snapshot.

Each source must be distinct and each scale nonzero. Stock dimensions remain independent. Cycles, missing references, mixed angular and length units, and invalid geometry are rejected. Text links also require the derived result to match the stated nominal value. Change only independent dimensions in edit probes. The existing limits of 64 total names, finite values and coefficients within ±1000, and bounded expression size still apply. Repeated expansion of long chains may exceed those limits. Products of two variables, general nonlinear formulas and simultaneous equation solving remain outside this grammar.

## Separate constraint benchmark

The [measured results](results/gen2/constraints.json) cover 24 requests. With the correct base operations supplied, all 24 recovered the intended dependency graph and all 144 original or edited solids matched. These figures isolate the controlled grammar and geometry backend. They do not measure neural operation generation or free-form language.

Four layouts each have six formula combinations. Within one layout all six initial solids coincide. Each combination has a distinct response across five independent edits to the two boss positions, two heights and plate thickness. The [reference constructor](cadbench/constraints2_eval.py) computes the expected dimensions directly and builds the corresponding workplane solid. Both construction routes use OCCT. The [native tests](tests/test_constraints2.py) also reimport one example in both formats and change three driving dimensions in FreeCAD before saving and reopening it.

Run the following from the project root after setup.

```sh
.venv/bin/python -m cadbench.constraints2 runs/constraints.json --jobs 2
.venv/bin/python -m unittest tests.test_constraints2 tests.test_affine
```
