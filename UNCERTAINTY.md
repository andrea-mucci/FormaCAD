# Asking for measurements before review

The measured draft command handles an upright box or cylinder with one centered vertical bore. Check the stock, placement, bore count, alignment and through or blind state manually. The intervals cover eight numeric fields only. A wrong operation can produce narrow intervals.

## Calibration after solver

Each camera configuration gets its own calibration from the frozen synthetic panel. No neural weights enter this fit. Each independent design contributes once per configuration.

1. The first 32 calibration designs set a scale for each numeric field. The scale is the root mean square residual within the predicted stock and cut group, floored at 0.01 mm. Groups with fewer than four successful fits use the pooled scale. An empty pool uses 1 mm.
2. On the remaining 64 designs, divide each absolute residual by its frozen scale and take the maximum across width, length, height, diameter, depth and the three midpoint coordinates. A missing fit scores infinity. The simultaneous 90% target uses the 59th smallest score, rounding (64 + 1) × 0.90 upward.
3. Multiply that score by each corresponding scale to get the interval half-width. The intervals vary by predicted group and camera. Two captures in the same group get the same widths. A missing fit triggers a request for another capture or a drawing. An infinite cutoff triggers questions for all independent dimensions. Unavailable intervals count as misses in the benchmark.

Split conformal prediction targets marginal joint coverage under exchangeable calibration and future designs with a fixed estimator. Missing or unbounded intervals counted as misses can reduce usable coverage. There is no separate guarantee for accepted drafts, an individual part, unseen families, physical scanners or a changed solver. Recalibrate after changing the capture distribution or fitting code. Inspect the measured coverage and wrong-review counts in the generation report.

## Private use

Use a trusted local solver calibration from the metrology benchmark. Keep inputs and outputs outside version control. Supply registered orthographic depth maps in the format described in [OPPOSING.md](OPPOSING.md). Choose the matching three-view or six-view file. The command rejects a different view count. Six-view inputs now undergo an [opposing camera check](ALIGNMENT.md) before fitting. Reacquire any flagged capture. Three-view inputs lack this check. The operator must check the remaining acquisition assumptions.

```sh
python -m formacad.cli.measured_draft "$CAPTURE" "$RESULTS/solver-6.json" "$FIRST"
python -m formacad.cli.measured_draft "$CAPTURE" "$RESULTS/solver-6.json" "$SECOND" --reply "$REPLY"
```

Each destination must be fresh. Read the private review.json to see the proposed stock, cut, dimensions, intervals and questions. Half-widths exceeding 0.50 mm trigger questions in descending uncertainty order. A cylinder needs one outer diameter and a through bore shares the stock height. Confirm these links before answering. If the geometry disagrees, stop and inspect it manually.

From Gen-48 onward, copy `preview_sha256` from the private initial review into the reply after checking it. Old replies without a digest are rejected. Changed camera values, calibration, placement mode or fit require a fresh review. A failed fit has no usable digest. This checks consistency only. It cannot authenticate an operator or verify the answers they enter.

For example, a reply for confirmed cylindrical stock with a through bore could be

```json
{"preview_sha256":"REPLACE_WITH_REVIEW_DIGEST","solid":"cylinder","through":true,"measurements_mm":{"width":45,"center_z":11}}
```

Use width, length, height, diameter, depth, center_x, center_y or center_z. Coordinates refer to the stock midpoint in the capture frame. Diameter refers to the bore. Repeat with all known replies together on each invocation. Contradictory linked dimensions, changed topology and invalid geometry are rejected. The operator remains responsible for measurement units and instrument error.

**With supplied measurements**, reported point intervals represent the assumed exact inputs and their linked dimensions. The original fit remains in the review record. The benchmark simulates perfect answers only when the predicted topology matches. It provides no evidence about human response accuracy.

Unresolved questions leave a review record without exporting a solid. A review decision exports an editable draft and checks the STEP round-trip. This check tests persistence of the proposed solid. Every output remains unapproved.

## Standalone parts and placement

By default the draft preserves the estimated midpoint in the capture frame. Use this for assemblies and placement-sensitive work. For a standalone part whose absolute location is irrelevant, pass `--local-frame` on both invocations. This explicitly puts the stock midpoint at the local origin. The original estimate remains in the private record. World-coordinate intervals are unavailable in the local output. Supplying a world coordinate in this mode is an error.

Every export requires a reply confirming the proposed stock and through state. First inspect the private proposal and check that the part really has exactly one centered vertical circular cut with no additional features. If no numeric questions remain, use an empty measurements object with those confirmed categories. A confirmation cannot make unsupported geometry valid. The CLI does not interpret free text or approve a design for manufacture.
