# Comparing every visible opening before an edit

[Spatial review](REVIEW_EDITS.md) now fits the dimensions of **every matched cut**, including linked occurrences and cuts outside the requested group. An inconsistent or incomplete fit stops the preview. Capture clearer views and independently compare the drawing with the part before retrying. Never use this check to authorize machining or an automatic edit.

## What the command checks

The existing association requires agreement on the stock envelope, positions and through and counterbore flags. For each observed center, the new check uses a local neighborhood based on the detected area and nearest center. It fits the dominant upper plane and groups recessed returns into supported floor levels. Connected misses from both axial directions supply evidence of a through opening. It fits circles to boundary crossings between adjacent rays, rejecting sparse edges, large angular gaps and inconsistent radii. A shoulder requires two diameters. A blind cut requires its own floor depth. Through depth follows stock height.

The fit uses the detected categories. It receives no nominal cut dimensions. The subsequent comparison requires agreement within 0.85 mm for each diameter and 0.40 mm for each independent depth. These are fixed engineering screening choices. They have no calibrated coverage guarantee. Partial views, common registration errors and dropout can mimic consistent circles or obscure a floor. The check assumes upright, circular, flat-bottom cuts and shared registration.

The local spatial preview now uses version 2. It records fitted values for each match, thresholds and the need for independent verification. All are covered by the confirmation digest. An older reply cannot export the new preview. Historical scripts explicitly invoke the previous check internally for replay. The editing CLI has no switch to weaken spatial checks. An explicit named-field edit without a camera still relies entirely on the supplied program.

## Paired stress tests

**With supplied measurements.** Each attempt supplies an editable drawing, known world target and intended 0.25 mm pilot reduction. The comparison counts previews issued. More is desirable only on nominal drawings. Every stale drawing is valid CAD. The requested pilot value remains correct. The pilot challenges change a different opening. Depth or shoulder challenges use the first eligible group. All nominal previews matched the intended program. Each denominator includes refusals. Different challenges and views of the same design are correlated.

On the reused Gen-47 development panel each cell shows the earlier count → screened count over eligible designs.

| Supplied drawing | Ordinary | Partial |
|---|---:|---:|
| Correct | 188 → 182 / 192 | 149 → 110 / 192 |
| Other pilot −2 mm | 188 → 0 / 192 | 149 → 1 / 192 |
| Other pilot −0.5 mm | 188 → 172 / 192 | 149 → 107 / 192 |
| Blind depth +1 mm | 149 → 0 / 153 | 112 → 0 / 153 |
| Shoulder diameter −2 mm | 152 → 0 / 155 | 120 → 0 / 155 |
| Shoulder depth −1 mm | 152 → 0 / 155 | 120 → 0 / 155 |

**After solver.** Before applying the nominal dimension thresholds, complete fits were available on 185/192 ordinary and 113/192 partial designs that passed the preceding association and stock checks, counting all attempts in the denominators. Conditional field mean absolute errors follow in mm. Counts are fitted occurrences. They exclude unavailable measurements.

| Fitted field | Ordinary error (count) | Partial error (count) |
|---|---:|---:|
| Pilot diameter | 0.199 (461) | 0.209 (282) |
| Blind depth | 0.021 (225) | 0.019 (136) |
| Shoulder diameter | 0.157 (232) | 0.166 (149) |
| Shoulder depth | 0.020 (232) | 0.020 (149) |

## Fresh paired check

**With supplied measurements.** The screen and thresholds were fixed before scoring the 192 fresh Gen-48 test designs. These are the same designs used in the view-request study. They share the upright stock generator. Here the second condition replaces **both** axial images on every design with separately sampled images in the same registered frame. There is no learned choice in this check. Counts again show earlier → screened previews.

| Supplied drawing | Initial | Both axial views repeated |
|---|---:|---:|
| Correct | 154 → 135 / 192 | 187 → 184 / 192 |
| Other pilot −2 mm | 154 → 0 / 192 | 187 → 0 / 192 |
| Other pilot −0.5 mm | 154 → 124 / 192 | 187 → 170 / 192 |
| Blind depth +1 mm | 116 → 0 / 151 | 146 → 0 / 151 |
| Shoulder diameter −2 mm | 121 → 0 / 155 | 150 → 0 / 155 |
| Shoulder depth −1 mm | 121 → 0 / 155 | 150 → 0 / 155 |

New captures recovered nominal previews. They also increased the number of subtly stale drawings that reached preview. The smaller discrepancy is within the screening limit. A zero count in any larger challenge gives no assurance for unseen parts. Keep manual inspection and obtain independent measurements for close tolerances.

**After solver.** Complete fits before the nominal comparison were available on 137/192 initial and 187/192 repeated designs. The same conditional field metric in mm follows.

| Fitted field | Initial error (count) | Both repeated error (count) |
|---|---:|---:|
| Pilot diameter | 0.210 (339) | 0.211 (468) |
| Blind depth | 0.023 (158) | 0.024 (223) |
| Shoulder diameter | 0.174 (154) | 0.164 (220) |
| Shoulder depth | 0.020 (154) | 0.023 (220) |

## Two-turn replay

**With supplied measurements.** Replaying the original scripted edits under the new screen completed 35/48 axial and 48/48 compound sequences. Of 192 planned edits, 169 produced correct previews, 13 axial attempts were refused and 10 subsequent edits were unreachable. All 83 attempted stale replies failed. All 24 plausible mistaken coordinates still produced alternative previews. Each alternative invalidated the previous confirmation. Human intent remains unverified.

**STEP round-trip.** All 169 issued intended exports reopened and matched their expected programs, or 169/192 planned edits. No runtime failure occurred.

## Reproduce locally

Use the locked CPU environment. Supply the two verified release directories and a private temporary directory outside the checkout. The commands emit only aggregate counts and errors. The unflagged spatial replay retains the historical protocol.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.eval.dimension_screen "${VISIBILITY_DATA:?}"
python -m formacad.eval.dimension_screen "${RECAPTURE_DATA:?}" --recapture
TMPDIR="${PRIVATE_TEMP:?}" python -m formacad.eval.spatial_edit --screen-dimensions
```

## Following the learned request

**With supplied measurements.** A further replay connects the [view-request policy](RECAPTURE.md) to the same preview screen. It selects at most one replacement before looking at the submitted drawing. On the same 192 designs, 108 registered repeats yielded 184 nominal previews, up from 135 initially. Replacing both views everywhere used 384 repeats and also yielded 184 nominal previews. Equal totals do not establish that the same cases passed.

The screened command still issued 167/192 previews with another pilot wrong by 0.5 mm. It issued zero with another pilot wrong by 2 mm (192 attempts), a stale blind depth (151), a stale shoulder diameter (155) or a stale shoulder depth (155). All counts concern scripted previews. The user still checks the part and decides whether to export. Misregistration was tested separately on cut recognition in the [retake stress study](RETAKE_STRESS.md).

```sh
python -m formacad.eval.dimension_screen "${RECAPTURE_DATA:?}" --recapture --policy "${REQUEST_WEIGHTS:?}"
```
