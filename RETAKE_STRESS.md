# When a requested view is unreliable

The [acquisition study](RECAPTURE.md) assumes the missing region clears and the replacement remains registered. This follow-up deliberately breaks those assumptions on the **same** 192 synthetic test designs. It is a diagnostic. No model or threshold changed. No physical observation entered this replay.

The policy decides from the initial six images. Its 74 upper and 34 lower requests stay fixed across all replacement conditions. The other 84 designs keep all their original inputs. The replay checks every action and every initial and ordinary repeat prediction against the previous private evidence. No reference data selects an action, replacement or fallback.

* **Initial** keeps the original observations.
* **Ideal** uses the registered repeat from the acquisition study. It retains fresh dropout and depth noise.
* **Persistent** intersects the repeat mask with the original mask and zeroes all invalid depths. Even original random misses remain unavailable, making this stricter than repeating a strip outage alone.
* **+1 and +2 columns** move only the requested repeat image to the right by one or two pixels. Mask and depth move together. Vacated columns are zero, clipped columns are discarded and calibration stays unchanged. Physical displacement depends on each capture’s pitch. Each shift starts from the ideal repeat.

## What changed

Every attempt counts. Success requires matching all openings within 2 mm and recovering every through and shoulder flag. Missing outputs and failed associations count as failures. Rows e and f pool two fits on the same designs. Every row uses the same learned acquisition decisions. The network in row e labels detected regions. Row f adds learned tie-breaking to the deterministic depth rule.

| Rung | Initial | Ideal | Persistent | +1 column | +2 columns |
|---|---:|---:|---:|---:|---:|
| a · Modal training signature | 4/192 | 6/192 | 4/192 | 4/192 | 3/192 |
| b · Footprint radius and rear mask | 106/192 | 137/192 | 104/192 | 118/192 | 77/192 |
| c · Nearest training regions | 164/192 | 192/192 | 166/192 | 171/192 | 108/192 |
| d · Depth solver | 154/192 | 188/192 | 157/192 | 167/192 | 108/192 |
| e · Raw network on detected regions | 328/384 | 384/384 | 332/384 | 342/384 | 216/384 |
| f · After solver with learned tie-break | 316/384 | 376/384 | 322/384 | 334/384 | 216/384 |

Each pair below counts recovered / lost attempts compared with initial observations. The remaining attempts kept the same success status.

| Rung | Ideal | Persistent | +1 column | +2 columns |
|---|---:|---:|---:|---:|
| a · Modal training signature | 2 / 0 | 0 / 0 | 1 / 1 | 0 / 1 |
| b · Footprint radius and rear mask | 34 / 3 | 2 / 4 | 25 / 13 | 9 / 38 |
| c · Nearest training regions | 28 / 0 | 2 / 0 | 20 / 13 | 1 / 57 |
| d · Depth solver | 34 / 0 | 3 / 0 | 26 / 13 | 6 / 52 |
| e · Raw network on detected regions | 56 / 0 | 4 / 0 | 40 / 26 | 2 / 114 |
| f · After solver with learned tie-break | 60 / 0 | 6 / 0 | 44 / 26 | 6 / 106 |

Changes in all-attempt success in percentage points versus initial observations, with 95% percentile intervals from 10,000 paired design resamples. These intervals keep conditions and both fits together and condition on the trained models.

| Rung | Ideal | Persistent | +1 column | +2 columns |
|---|---:|---:|---:|---:|
| a · Modal training signature | +1.04 [+0.00, +2.60] | +0.00 [+0.00, +0.00] | +0.00 [-1.56, +1.56] | -0.52 [-1.56, +0.00] |
| b · Footprint radius and rear mask | +16.15 [+10.42, +21.88] | -1.04 [-3.65, +1.56] | +6.25 [+0.00, +12.50] | -15.10 [-21.88, -8.33] |
| c · Nearest training regions | +14.58 [+9.90, +19.79] | +1.04 [+0.00, +2.60] | +3.65 [-2.08, +9.38] | -29.17 [-35.94, -22.92] |
| d · Depth solver | +17.71 [+12.50, +23.44] | +1.56 [+0.00, +3.65] | +6.77 [+0.52, +13.02] | -23.96 [-30.73, -17.19] |
| e · Raw network on detected regions | +14.58 [+9.90, +19.79] | +1.04 [+0.00, +2.60] | +3.65 [-2.08, +9.38] | -29.17 [-35.94, -22.92] |
| f · After solver with learned tie-break | +15.62 [+10.42, +20.83] | +1.56 [+0.00, +3.65] | +4.69 [-1.56, +10.94] | -26.04 [-32.81, -19.27] |

## What confidence can hide

Each cell shows coverage / error risk among issued predictions. Incorrect associations remain errors even when the classifier is confident. First use every available prediction.

| Rung | Initial | Ideal | Persistent | +1 column | +2 columns |
|---|---:|---:|---:|---:|---:|
| a · Modal training signature | 1.0000 / 0.9792 | 1.0000 / 0.9688 | 1.0000 / 0.9792 | 1.0000 / 0.9792 | 1.0000 / 0.9844 |
| b · Footprint radius and rear mask | 0.9844 / 0.4392 | 1.0000 / 0.2865 | 0.9844 / 0.4497 | 1.0000 / 0.3854 | 0.9792 / 0.5904 |
| c · Nearest training regions | 0.9844 / 0.1323 | 1.0000 / 0.0000 | 0.9844 / 0.1217 | 1.0000 / 0.1094 | 0.9792 / 0.4255 |
| d · Depth solver | 0.9844 / 0.1852 | 1.0000 / 0.0208 | 0.9844 / 0.1693 | 1.0000 / 0.1302 | 0.9792 / 0.4255 |
| e · Raw network on detected regions | 0.9844 / 0.1323 | 1.0000 / 0.0000 | 0.9844 / 0.1217 | 1.0000 / 0.1094 | 0.9792 / 0.4255 |
| f · After solver with learned tie-break | 0.9844 / 0.1640 | 1.0000 / 0.0208 | 0.9844 / 0.1481 | 1.0000 / 0.1302 | 0.9792 / 0.4255 |

Now limit coverage to at most half of all attempts by confidence. Tied scores stay together. A dash means no predictions at this operating point.

| Rung | Initial | Ideal | Persistent | +1 column | +2 columns |
|---|---:|---:|---:|---:|---:|
| a · Modal training signature | 0.0000 / — | 0.0000 / — | 0.0000 / — | 0.0000 / — | 0.0000 / — |
| b · Footprint radius and rear mask | 0.5000 / 0.3438 | 0.5000 / 0.1146 | 0.5000 / 0.3646 | 0.5000 / 0.2708 | 0.4896 / 0.5213 |
| c · Nearest training regions | 0.5000 / 0.1042 | 0.5000 / 0.0000 | 0.5000 / 0.0938 | 0.5000 / 0.1250 | 0.5000 / 0.3438 |
| d · Depth solver | 0.2083 / 0.1750 | 0.2031 / 0.0000 | 0.2083 / 0.1500 | 0.1667 / 0.0312 | 0.1615 / 0.4194 |
| e · Raw network on detected regions | 0.5000 / 0.1406 | 0.5000 / 0.0000 | 0.5000 / 0.1354 | 0.5000 / 0.1406 | 0.5000 / 0.4635 |
| f · After solver with learned tie-break | 0.2083 / 0.1750 | 0.2031 / 0.0000 | 0.2083 / 0.1500 | 0.1667 / 0.0312 | 0.1615 / 0.4194 |

## Decision

Complete spatial matches numbered 167 initially, 192 with ideal repeats, 169 with persistent misses, 171 with a one-column shift and 109 with a two-column shift, each out of 192. A shifted image can change both detected counts and apparent centers. The test intentionally measures sensitivity to an incorrect shared frame.

**Raw network.** Retrieval tied the network on all-attempt success in every condition. With a two-column shift, keeping the most confident half raised network risk to 46.35% from 42.55% among all issued predictions. High confidence in the cut type cannot establish correct placement.

Keep the initial observation for comparison. Check registration and whether coverage actually improved before accepting any replacement. If either is uncertain, request calibrated evidence and human review. These diagnostics neither implement that check nor estimate how frequently a physical camera will fail.

## Reproduce

Use the verified releases, private policy directory and fits from the [acquisition study](RECAPTURE.md). Set ORIGINAL, EXPANDED and PRIVATE as there. Keep the new output outside the checkout. Replay checks every prediction and aggregate. The private summary includes per-fit totals, complete tied confidence curves, missing outputs, matched genus and paired intervals for all six rows.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -- "${ORIGINAL:?}/data" "${EXPANDED:?}/data" "$EXPANDED/study" "${PRIVATE:?}/data" "$PRIVATE/final" "$PRIVATE/stress"
python -m formacad.eval.retake_stress "$@"
python -m formacad.eval.retake_stress "$@" --verify
python -m unittest discover -s tests -p test_retake_stress.py
```

## Exploratory check before accepting a repeat

Since Gen-49 the command reports these historical checks under `image_decision`. A final review recommendation also requires [independent fixture readings](REGISTRATION.md).

After seeing the failures above, we applied the existing [alignment](ALIGNMENT.md) connected-patch limit to the two axial masks. This check is available through the request command with `--replacement`. Supply another six-view archive in the same frame, changing only the requested axial image. An unchanged archive, a change to the wrong image or altered camera metadata is rejected. A connected patch larger than five pixels present in just one axial mask prompts realignment or recapture. The output is a recommendation for manual inspection. Other commands accepting a standalone camera archive cannot know whether it contains a repeat.

Of 108 requested replacements per condition, the check blocked one ideal, 102 persistent, 108 one-column and 108 two-column replacements. The 84 designs without requests were unchanged. The following counts include blocked designs as unsuccessful, without falling back to the original image. The two last rows count both fits.

| Rung | Ideal | Persistent | +1 column | +2 columns |
|---|---:|---:|---:|---:|
| a · Training mode | 6/192 | 2/192 | 2/192 | 2/192 |
| b · Radius and rear mask | 136/192 | 64/192 | 61/192 | 61/192 |
| c · Retrieval | 191/192 | 90/192 | 84/192 | 84/192 |
| d · Depth rule | 187/192 | 89/192 | 83/192 | 83/192 |
| e · Raw network | 382/384 | 180/384 | 168/384 | 168/384 |
| f · After solver | 374/384 | 178/384 | 166/384 | 166/384 |

This diagnostic reuses the cases that motivated the check. Shared motion, small depth changes and errors that preserve silhouettes may pass. Verify registration independently. Reproduce from the verified stress evidence above and check an individual replacement privately with the following commands.

```sh
python -m formacad.eval.repeat_screen "$PRIVATE/data" "$PRIVATE/final/request.pt" "$PRIVATE/stress"
python -m formacad.cli.request_view "${OBSERVATION:?}" "$PRIVATE/final/request.pt" "$PRIVATE/data/manifest.sha256" --replacement "${REPLACEMENT:?}"
```

## Fresh motion check

Before scoring another panel, we added a depth comparison to the patch check. The requested image must retain at least 32 matching valid ray positions. The median absolute change over those positions must be at most 0.40 mm. These are screening choices. The extra check left all exploratory counts above unchanged. The CLI runs both checks.

The [motion panel](formacad/eval/repeat_motion.py) freezes 96 additional synthetic profiles disjoint under the compound identity check from all three compound releases. Each gets one forced upper or lower retake. A circular outage obscures the original image. The repeat uses freshly rendered OCCT geometry with noisy depths and dropout. The camera calibration remains fixed. Conditions share the repeat noise seed. These are paired screen tests with 96 attempts per condition. They do not measure the request policy or cut predictions.

* All 96 aligned repeats passed. All 96 persistent circular outages were refused.
* All 96 lateral translations of 2 mm were refused. **40/96 translations of 0.5 mm passed.**
* A 1 mm axial translation passed the mask check in 96/96 cases. The added depth check refused all 96.
* **48/96 rotations of two degrees about the camera Z axis passed.** A matching silhouette is insufficient for registration.

The two thresholds were fixed before these observations. Both checks remain advisory. Use independent registration references when orientation or close tolerances matter. Run `python -m formacad.eval.repeat_motion` to regenerate the aggregate counts.
