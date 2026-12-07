# Independent measurements before a compound edit

Use this optional check when a stale source dimension could change the intended edit. The standard [camera screen](DIMENSION_SCREEN.md) still runs first. This check covers the **source** of a spatial edit to upright compound stock. A reviewer must still confirm the intended target, the edit itself and the suitability of the resulting design. The default camera-only command remains available.

## Prepare private evidence

Keep all arguments outside version control. Use a new output directory for each command.

```sh
python -m formacad.cli.measurement_template "$source" "$views" "$blank"
python -m formacad.cli.review_edit "$source" "$change" "$preview" \
  --observation "$views" --measurements "$blank/measurements.json" \
  --record "$instrument_file" --source-tolerance-mm 0.10
```

Between the commands, complete the blank JSON from an independent instrument record for the same specimen. Leave the camera digest unchanged. Enter the lowercase SHA-256 of the original record bytes as `record_sha256`. Set `independent_same_specimen` to true only after checking provenance and registration. Record the observed solid as `box` or `cylinder`, each pilot as `blind` or `through` and each shoulder as `present` or `absent`.

Supply every requested numeric reading as a millimetre `value` and a positive absolute error `bound`. Include instrument and alignment uncertainty. A standard deviation alone is insufficient to establish a bound. The stock midpoint is in world coordinates. Each cut uses XY offsets from that midpoint, in source offset order starting at zero. Measure every linked occurrence separately. Blind and shoulder depths start at the top face. Through depth follows stock height. If evidence is missing or unreliable, stop and obtain better measurements.

**With supplied measurements.** Choose a common source tolerance greater than zero and at most 0.50 mm. The example uses 0.10 mm. Each field must satisfy `abs(value − nominal) + bound ≤ tolerance`. The test is per coordinate. It cannot establish a radial tolerance, a geometric tolerance stack or manufacturing accuracy.

Read the private preview, inspect the supplied packet and compare it with the instrument file. To request a draft, repeat the review command with a fresh destination and add `--reply "$reply"`. The reply contains the current `preview_sha256` and `export_for_review` set to true. The command recomputes the camera digest, measurement checks and record hash. Changing the readings, tolerance, source, camera, request or record invalidates the previous reply. Omitting the options cannot reuse a measured confirmation. An operator can still explicitly start a separate camera-only review.

**STEP round-trip.** Confirmed export reopens the proposed solid and checks its geometry. Approval remains false. Record hashes detect changed bytes. FormaCAD cannot authenticate a record, parse its instrument readings, establish calibration or verify that it belongs to the specimen. A mistaken but plausible target can still pass.

## Paired diagnostic

```sh
python -m formacad.eval.supplied_edit "$recapture_release" "$request_checkpoint"
```

This reuses all 192 Gen-48 test designs and the frozen requested views before optional replacement screening. Each challenge changes the first non-target pilot in source group order. The same designs recur across challenges. Every refusal counts. The diagnostic compares two review checks with the same upstream predictions. No reconstruction ladder was refitted or reranked.

**With supplied measurements.** Simulated readings use independent uniform perturbations from −0.03 to +0.03 mm around each true value, a declared 0.03 mm bound, exact profile labels and a 0.10 mm source tolerance. The false-record control instead centers readings on the submitted source. Each arm uses the same pseudorandom draws for a design. Counts below are issued previews, including wrong ones.

| Source challenge | Camera alone | Consistent independent readings | False report matching submitted source |
|---|---:|---:|---:|
| Unchanged | 184/192 | 184/192 | 184/192 |
| Pilot reduced by 0.04 mm | 184/192 | 184/192 | 184/192 |
| Pilot reduced by 0.11 mm | 184/192 | 0/192 | 184/192 |
| Pilot reduced by 0.50 mm | 167/192 | 0/192 | 167/192 |

**With supplied measurements.** The unchanged and smallest discrepancies fit the band by construction. A truthful bounded reading cannot admit an out-of-band value under this rule. This tests implementation and the consequences of false evidence. It supplies no learned gain, independent physical validation or field error rate. The replay exercises the interval comparison in memory. Focused tests separately exercise file integrity, stale confirmation refusal and one reviewed export. F-10 stays open pending real measurements and independent operator trials.

## Carry a replacement into the reviewed export

When the spatial observation includes a replacement, add all three options below to **both** the preview and confirmation commands. Use the updated archive as the observation. Complete the measurement packet against that archive. Choose `positive` for the upper Z view and `negative` for the lower one.

```sh
--initial "$ORIGINAL" --fixture "$FIXTURE" --repeat-side positive
```

The command reruns the [image and surveyed fixture checks](REGISTRATION.md) and binds the initial capture, replacement, side, marker readings and screen result into the preview digest. A different record or an omitted check invalidates that confirmation. The operator declares the repeated side. This verifies consistency of the replacement, independently of which policy requested it. A standalone archive cannot reveal whether it contains a replacement. A separate review without these options has no registration evidence. Check that the part stayed fixed to the surveyed fixture.

## Combined replay

The [review replay](formacad/eval/review_chain.py) reuses all 192 irregular-occlusion designs after inspecting the policy comparison. This is a diagnostic of the selected rule. A supplied source and world target specify a reduction of one pilot diameter by 0.25 mm. The replay checks the complete proposed program against that single intended change before simulating confirmation. No operator participates. The prior classifier scores do not enter this path.

**With supplied measurements.** The batch spends 75 repeats using upper first. Survey and paired readings use the same synthetic marker assumptions as the [fixture study](REGISTRATION.md), with 0.03 mm noise per coordinate. The repeated markers undergo the same motion as the image. The source measurements use the truthful bounded simulation above. Every repeat must pass the image and fixture checks. An unrequested design uses its original images. The spatial screen runs before the independent source comparison. There is no fallback after a refused repeat.

**STEP round-trip.** With clear aligned repeats, 122/192 planned drafts reopened. The replacement screen refused 35 and spatial or source review refused another 35. With persistent gaps, motion, or both, every requested replacement was refused and only 82/192 drafts reopened in each condition. Those 82 all used unchanged initial captures. The 117 unrequested designs were evaluated once and counted in every paired condition. No incorrect preview was observed among issued drafts. No draft received manufacturing approval. Temporary bundles are discarded after verification.

```sh
python -m formacad.eval.review_chain "$OCCLUSION_DATA" "$FRESH_PRIVATE_RESULT"
```
