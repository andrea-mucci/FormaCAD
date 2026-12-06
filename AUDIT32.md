# Gen-32 tunnel review

A close-looking STEP can contain extra tunnels. For example, a bore between camera rays can leave all three depth maps unchanged. The Gen-32 review compares the tunnel count of the reopened solid with the openings visible in the input. It keeps the [Gen-31 projection checks](GEN31.md), including depth disagreement, silhouette overlap and filled openings.

## How to interpret a warning

The screen assumes a single connected solid with one closed shell. Its genus counts independent tunnels. The three registered 64 × 64 silhouettes supply two estimates.

* For possible missing tunnels, count enclosed air regions of at least eight pixels in each view. Air pixels touching diagonally can connect to the exterior. Take the largest count across views because several views can show the same opening.
* For unconfirmed tunnels, count even single-pixel openings in every view. Only edge-adjacent air pixels connect. Sum all three counts to give the proposed solid the benefit of ambiguous evidence.

A count outside this interval triggers inspection. The interval is a heuristic. A real oblique passage may be invisible from all three cameras. Folded surfaces can enclose a gap in projection without forming a tunnel. Even matching counts can hide a misplaced bore or a missing blind recess. Request an oblique view, a cross-section or explicit dimensions where needed. A warning never fills a hole or changes the design.

## Use and reproduce

`cadbench.audit32.review(arrays, step_path)` reads registered observations and a candidate STEP. It returns an advisory `accepted` flag, reasons, the original projection report and pixel counts. An unavailable audit requests inspection. For a candidate mesh use `inspect(arrays, triangles)`, which requires a closed, consistently oriented triangle shell. Prefer the STEP route for CAD surfaces with tessellation seams.

To repeat the paired advisory comparison, supply a private release and its completed Gen-29 baseline. Repeat the pair option for additional releases. Use a fresh output file.

```sh
umask 077
python -m cadbench.audit32 --pair "$RELEASE" "$CAD29" --output runs/audit-local.json
```

The comparison covers the inherited returns used by the Gen-31 advisory benchmark. It verifies the release index, baseline files and project identity. Only after screening does it compare the candidate tunnel count with the reference. Both screens see the same candidates. Duplicate projects or unavailable audits invalidate the comparison. The output contains project identities and must stay private.

A false alarm in this comparison means a warning on a matching tunnel count. The geometry may still be wrong. Historical cases informed the design of this screen, so use independent data to estimate performance on new shapes. Run `python -m unittest discover -s tests -p test_audit32.py` for synthetic controls.
