# Gen-40 dimensional inspection in millimetres

Use this check for the registered fluted family with one solid, horizontal caps, through channels and optionally flat-bottomed blind wells. A pass means the measured dimensions and counts agree within the chosen screening band. It does not certify the full surface, manufacturing process or fit.

## Inspect a candidate against a nominal STEP

Use trusted files in the same physical frame. The reader uses CadQuery and OCCT, verifies one valid positive-volume solid, and checks the expected single-shell layout. Keep both inputs and the report private.

```sh
umask 077
python -m cadbench.precision40 pair --reference nominal.step --candidate reopened.step \
  --tolerance-mm 0.05 --tolerance-mm 0.20 --output inspection.json
```

No registration, centering or scaling is fitted. The default bands are ±0.01, ±0.10 and ±0.50 mm. These are illustrative absolute limits per scalar. Supply limits appropriate to the drawing. A shifted part can have correct spans and still fail.

* OCCT computes XYZ limits and spans directly on the boundary representation with optimal bounding boxes and triangulation disabled.
* The two end faces provide the top and bottom opening wires. Other horizontal planes identify blind floors. For each wire, the five values are the bounding-box midpoint X, Y, Z followed by X and Y spans. These projected widths can differ on elliptical openings. The midpoint is a position measure. Floor Z is measured in the common datum frame.
* Match each feature class independently by minimum total Euclidean midpoint distance. Preserve indices and report missing and extra features. Signed errors are candidate minus nominal.
* Every scalar must pass, and both genus and feature counts must match. The largest matched error alone can hide a missing hole. Matching by proximity cannot establish which top opening connects to which bottom opening.

## Reproduce the synthetic test

Run after a completed Gen-40 STEP replay. Repeat with each separately trained wider model's replay directory.

```sh
python -m cadbench.precision40 replay --root "$REPLAY" --dataset "$SHARED_DATA" \
  --output "$PRIVATE/inspection.json"
```

The audit regenerates and checks each held-out capture. It reopens actual draft and edited STEP files and measures two independent comparisons for each returned part.

| Comparison | Nominal solid | Question |
| --- | --- | --- |
| Target | Smooth OCCT build of the original generating recipe, with the requested channel change applied for edits | Did the model recover the requested dimensions? |
| Transfer | Smooth OCCT rebuild of the model's own predicted recipe | Did serialization preserve those measured dimensions? |

Both references use the same smooth construction as export. The target comes from the known synthetic design. The input observations came from a faceted rendering of that design, so recovering the exact nominal can be ambiguous. A small transfer error only establishes consistency within this implementation. Numerical differences below the geometric kernel's resolution have no physical significance.

Pass counts use every requested case as the denominator. Unreturned edits, including clarification questions, cannot pass. Mean span errors use measured outputs. Local means pool matched features, with missing and extra counts reported separately. Compare those means alongside coverage. A partial layout can have small matched errors.

For production work, use explicit datums and individual drawing tolerances. Check minimum wall thickness, full-depth bore profiles, surface deviations, clearances and geometric tolerances separately. Calibrate the printer, material and inspection process against physical specimens. The synthetic benchmark supplies no evidence of achievable as-printed tolerances.

## Six-design smoke test

The first parent seed, compact continuation, large continuation and factor-12 continuation each produced six drafts and six edits. Every model recovered the requested final through count on all six fixtures. Three of six original drafts per model matched all visible opening positions under the projection test.

All 48 reopened files agreed with the measured dimensions of their own predicted recipes within ±0.01 mm. Zero matched every measured nominal target even within ±0.50 mm. These are correlated outputs on six generated designs. The results identify dimensional inference as a limitation. They do not measure machining or printing accuracy.

| Draft | Mean absolute X span error | Y span | Z span |
|---|---:|---:|---:|
| Compact | 2.544 mm | 2.759 mm | 2.237 mm |
| Large | 2.591 mm | 2.627 mm | 1.938 mm |
| Factor 12 | 2.848 mm | 2.547 mm | 1.945 mm |

In the [assisted condition](GEN40.md), the large and factor-12 drafts each met the supplied values on six of six designs at ±0.01 mm. Neither met the full inspection on any design. In each group, five compatible changes to through count retained the supplied dimensions, and five attempts to remove a locked blind floor were rejected. The remaining single-channel blind design had no alternate compatible count. Use explicit dimensions for critical interfaces. Extend constraints and inspection to feature positions and full profiles before relying on the inferred shape.
