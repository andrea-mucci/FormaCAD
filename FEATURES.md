# Relative placement, shared dimensions and machined holes

4 December 2026

The project now takes written requests for edge-relative holes, mirrored patterns, counterbores and countersinks. The expanded absolute-coordinate parser also understands more ways to describe hole and slot positions. All produce editable CAD proposals. **Check the proposed dimensions, reference edges and shared parameters before export.**

The project ZIP contains the weights, an offline **feature-results.html** benchmark explorer, two new review pages and a voluntary human evaluation form. The separate **kernel-data.zip** contains the new directly generated OCCT geometry.

## Try the models

Follow [local setup](README.md) and [FreeCAD configuration](FREECAD.md). Use the extracted project as your working directory. Choose fresh output paths.

### Edge offsets and symmetry

Open the [editable example](results/relative/demo/part.FCStd). The plate is 120 × 80 mm. Four holes share a 7 mm diameter. Their centers are 15 mm from the side edges and 12 mm from the top or bottom edges. Resize the plate to 140 × 90 mm. The centers move from (±45, ±28) to (±55, ±33) mm. The margins stay fixed. Compare with the [resized STEP](results/relative/demo/edit-0.step).

```sh
make setup
make doctor
prompt='Plate width 120 mm, depth 80 mm, thickness 8 mm. Four mirrored holes, diameter 7 mm, 15 mm from the left edge and 12 mm from the bottom edge.'
.venv/bin/python -m cadbench.cad_request propose "$prompt" --output runs/offsets
```

Open **runs/offsets/review.html**, change the stock dimensions or anchors and inspect the live center coordinates. Confirm the design, download reviewed.json and put it in the project folder. The optional edit below changes width alone.

```sh
.venv/bin/python -m cadbench.cad_request export reviewed.json --edit width=140 --output runs/offset-part
```

The [relative model](RELATIVE_PLUS.md) supports one through-hole pattern with a shared diameter, one anchor per axis and optional reflection on either or both coordinates. Edge distances run inward. Offsets from the center can be signed. Arbitrary feature-to-feature equations and multiple patterns in one request remain outside this grammar.

### Counterbores and countersinks

Open the [editable example](results/seat/demo/part.FCStd). The two cuts share the through diameter and mouth diameter. Increase **Param_h1_diameter** from 6 to 8 mm. Both bores widen. The flat recess stays 4 mm deep while the 90° conical recess becomes 2.5 mm deep. See the [edited STEP](results/seat/demo/edit-0.step).

```sh
prompt='Plate width 120 mm, depth 80 mm, thickness 14 mm. Counterbore X -28 mm, Y 12 mm, bore diameter 6 mm, mouth diameter 13 mm, recess depth 4 mm. Countersink 90 degrees X 25 mm, Y -10 mm, same bore as previous, same mouth as previous.'
.venv/bin/python -m cadbench.cad_request propose "$prompt" --output runs/seats
```

Open **runs/seats/review.html**. This example triggered a low-score warning. Check the proposed profiles, depths, links and X/Y signs. Save the reviewed JSON as seats.json in the project folder.

```sh
.venv/bin/python -m cadbench.cad_request export seats.json --edit h1_diameter=8 --output runs/seat-part
```

The [machining parser](SEAT.md) handles rectangular plates and independently positioned openings. Supply the top diameter and through diameter. Give a recess depth for flat shoulders. For conical seats, specify a 90° included angle or a depth that determines the taper. A shared dimension refers to the corresponding field of the preceding hole. The editor allows corrections to links, sizes and profile types.

### Which parser runs

A rule-based selector chooses one specialized network per request. Override it with `--mode relative`, `seat`, `position` or `binding`. The expanded models are the defaults for relative and absolute placement. The earlier checkpoints remain accessible through `relative-original` and `position-original`. The [absolute placement guide](POSITION_PLUS.md) covers individually positioned holes and slots. The [binding guide](BINDING.md) covers fixed quarter-span patterns, bosses and pockets.

The selector checks wording and can choose incorrectly. It routed all 1,272 supported development and evaluation examples to the intended parser after adjustments. These examples informed routing. Requests combining grammars, such as edge-linked countersinks or mixed slots and stepped seats, still require separate design work. The project remains a set of small task-specific networks trained from scratch.

## Benchmark

Every match requires the correct solid at the supplied dimensions and after the specified change. Failed interpretations stay in the denominator. Warning counts include only compiled proposals. The explorer shows 328 requests with reference values, predicted bindings, errors and before-and-after outcomes.

| Task and sample | Earlier matches | Current matches | Current proposals without warnings |
|---|---:|---:|---:|
| Absolute positioning, reordered fields | 60/60 | 60/60 | 20 |
| Absolute positioning, alternate wording | 12/60 | 60/60 | 60 |
| Absolute positioning, separate AI descriptions | 15/24 | 20/24 | 3 |
| Relative placement, reordered fields | 36/36 | 36/36 | 32 |
| Relative placement, alternate wording | 0/36 | 36/36 | 27 |
| Relative placement, separate AI descriptions | 6/16 | 13/16 | 0 |
| Machining, reordered fields | — | 44/48 | 20 |
| Machining, alternate wording | — | 22/48 | 0 |

The earlier relative model was built during this milestone. Its zero on alternate wording prompted a second training run. Both expanded placement models were tested against phrases that informed development and against separate AI descriptions withheld from their respective trainers until weights were frozen. The separate author knew the grammar and earlier examples. Human generalization remains unmeasured.

The relative model missed a reflection, swapped plate axes and rejected one invalid interpretation on the separate set. The absolute model gained six matches and lost one. For machining, the subsets with shared dimensions matched 22/24 reordered and 12/24 alternate requests. One different assignment gave the same tested geometry, so geometry agreement alone cannot prove every link is correct. These small samples and the high warning rates make manual review essential.

The [absolute](results/position-plus/summary.json), [relative](results/relative-plus/summary.json) and [machining](results/seat/summary.json) reports preserve all denominators. The sum of the four logged CPU training times was about 80 seconds, excluding generation, scoring, verification and packaging. External spend was **$0**. No cloud GPU or paid API was used.

## Geometry and verification

The [direct OCCT generator](cadbench/kernel_data.py) created 192 additional synthetic requests and independently reconstructed all 184 relative and machining benchmark targets. All 752 nominal and edited BREP states passed validity, analytical volume, serialization and comparison with separately built editable geometry. The [collection guide](KERNEL_DATA.md) describes the archive. Keep evaluation targets out of training. These counts represent records, without a uniqueness claim.

The two FreeCAD demonstrations passed all eight native states together. The [direct STEP audit](results/kernel/demo-audit.json) verified the saved exports. The bulk BREP checks do not imply that all 752 states were reopened in FreeCAD. The construction paths share OCCT. No tool access, manufacturing tolerance, load capacity or physical printability was verified.

## Reproduce

The archive includes all required checkpoints. A Git checkout alone omits weights. The individual [absolute](POSITION_PLUS.md), [initial relative](RELATIVE.md), [expanded relative](RELATIVE_PLUS.md) and [machining](SEAT.md) guides include full retraining and geometry commands. The following replay commands verify saved predictions without recomputing every solid.

```sh
make test
.venv/bin/python -m cadbench.position_plus_eval --replay
.venv/bin/python -m cadbench.relative_plus_eval --replay
.venv/bin/python -m cadbench.seat_eval --replay
.venv/bin/python scripts/feature-report.py runs/results.html
.venv/bin/python scripts/occt-audit.py results/relative/demo results/seat/demo
for group in synthetic relative relative-plus seat; do
  .venv/bin/python -m cadbench.kernel_data "$group" "runs/kernel/$group" --jobs 3 || exit 1
done
.venv/bin/python -m cadbench.kernel_data package runs/kernel-data.zip \
  --roots runs/kernel/synthetic runs/kernel/relative runs/kernel/relative-plus runs/kernel/seat
```

## Human evaluation and next step

No verified human responses were available. The [new study](FEATURE_STUDY.md) contains eight diagrams for relative placement and machining. The [earlier form](REVIEW.md) covers twelve fixed-layout designs. Each accepts partial submissions and requires consent for private local evaluation. Keep response text and author codes private. Report aggregate results only.

Prioritize independent human wording and improved clarification on ambiguous references. Then test combining edge-linked coordinates with stepped and tapered holes in one editable graph. Keep author groups separate when developing the next model.
