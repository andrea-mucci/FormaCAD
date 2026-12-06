# Recover and inspect registered fluted solids

[Overview](GEN41.md) · [Drawing dimensions and edits](GEN40.md) · [Gen-40 measurement contract](PRECISION40.md)

All coordinates use millimetres in the original frame. The base must lie at Z zero. Use trusted STEP files. The readers invoke native CAD libraries in the current process. Use an isolated environment for untrusted files.

## Recover an editable recipe from STEP

```sh
umask 077
p=.venv/bin/python
"$p" -m cadbench.profile41 "$STEP" --tolerance 0.01 --output runs/recovered41
```

The input is a single solid in the existing fluted family with one to three ordered channels. The outer shape can bend, twist and vary in radius. The solver uses horizontal caps, opening widths and blind floors. It estimates aspect from the top openings. It tests three to ten lobes against the bottom contour using periodic cubic interpolation. Two interior sections at 12.5% and 50% of height constrain twist, bend and waist. Multiple twist starts reduce local minima. A nearly circular profile can be underdetermined and is rejected. With all channels open, the hidden floor fraction is unobservable. The record uses 0.2 and flags that choice. Specify a floor height before relying on a later blind edit.

The solver writes the editable recipe, a smooth STEP and a review report only after reopening the export. It checks overall bounds, spans, feature counts, centers, widths, floor elevations and genus. It compares every closed loop at five other heights using bidirectional sampled point-to-segment distances. Two different arc-length sample counts reduce sensitivity to matching sample phases. At 0.01 mm the counts are 2,048 and 2,304 per loop. These are sampled diagnostics. They do not bound continuous surface error. Input geometry outside the family may be refused or fit ambiguously. The original feature tree and design intent remain unknown.

## Check individual limits

Write a JSON drawing like the following example. Each scalar uses an inclusive lower and upper limit, so asymmetric tolerances are supported. Omitted dimensions stay unchecked. Use an empty feature list to require zero features of that class.

```json
{
  "box": {"min_z": [-0.001, 0.001], "span_z": [49.98, 50.05]},
  "top": [{"x": [-0.02, 0.02], "y": [-0.02, 0.02], "width_x": [7.99, 8.01]}],
  "bottom": [{"width_y": [7.98, 8.02]}],
  "floors": [],
  "web": {"minimum_mm": 2, "z_mm": [5, 25, 45]}
}
```

Box fields are min, max or span followed by an underscore and x, y or z. Feature fields are x, y, z, width_x and width_y. Centers are bounding-box midpoints. Each specified class requires the exact number of listed features. Assignment first maximizes the number of pairs satisfying every specified limit, then minimizes excess. A feature cannot satisfy two rows. Signed excess is zero inside the interval, negative below and positive above. Neither matching nor counts establish connectivity between specific top and bottom openings.

The optional web check measures the shortest OCCT distance between distinct boundary wires in each requested horizontal section. It can detect a narrow gap between holes or between a hole and the exterior. Choose interior elevations away from floors. At least one plane must have two boundaries. This test can miss narrowing between planes, self-approach of one boundary, sloped wall thickness and floor thickness.

```sh
"$p" -m cadbench.inspect41 --step "$STEP" --drawing "$DRAWING" --output inspection.json
"$p" -m cadbench.checked41 "$DIMENSIONED" --confirm-through "$COUNT" \
  --drawing "$DRAWING" --output runs/revised41
```

The second command takes a [Gen-40 dimensioned proposal](GEN40.md). It checks the source hashes, reapplies the existing locked dimensions after the channel edit, and then tests the new drawing. Only a passing proposal is retained. A completed inspection outside limits exits with code 2 and keeps a diagnostic report. Invalid inputs or failed construction can raise an error before a report exists. Always check the exit status and decision in the new directory.

## Benchmark

```sh
"$p" -m cadbench.profile41_eval --count 18 --workers 3 --output runs/profiles41
"$p" -m cadbench.inspect41_eval --study runs/profiles41 --output runs/inspection41
```

The benchmark generates smooth STEP inputs independently from the six earlier recipes and eighteen fresh recipes. Recovery sees the STEP only. The evaluator applies a 10% height increase independently to the inferred and original recipes and checks both solids again. The drawing benchmark checks the recovered STEP against nominal intervals, reversing feature order. It also supplies an impossible web requirement and deliberately displaced openings as rejection controls. Those large violations test the decision logic. They do not measure sensitivity near tolerance limits.

Within this family the longest loop is the exterior. Match it first, then assign the remaining loops by center. This matters when a bore and the perimeter have the same center. A development run exposed that ambiguity. The final fresh series starts at generator index 9700000 and excludes the diagnostic cases. In addition to the large rejection controls, the inspection replay moves a height limit 0.001 mm above and below the same measured value. This checks the comparison logic at the boundary. It does not demonstrate micrometre measurement accuracy.

## Registered STEP results

All 6 historical and 18 fresh recipes were recovered and passed the height edit at 0.01 mm. The table gives upper bounds rounded up from the maximum observed deviations in millimetres.

| Cohort | Original dimensions | Original sampled sections | Edited dimensions | Edited sampled sections |
|---|---:|---:|---:|---:|
| Historical | 0.000034 | 0.000180 | 0.000034 | 0.000182 |
| Fresh | 0.000087 | 0.000430 | 0.000087 | 0.000432 |

The source and reconstruction use the same CAD family and kernel. Testing independent CAD authors, different kernels, missing datums and out-of-family solids remains necessary.

All 24 drafts passed the nominal drawing. All 24 displaced opening specifications and all 24 excessive web requirements were rejected. Across the same drafts the height comparison accepted all 24 limits placed just above the measured height and rejected all 24 placed just below.
