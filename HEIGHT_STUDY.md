# Height from opposing views

Use `python -m formacad height` for a separate, review-only height reading on approximately upright parts with broad parallel ends. It requires six registered metric depth images. It ignores cached points, normals, recipes and learned estimates. A failed check requests recapture by stopping without an estimate. No fallback, edit, export or automatic approval occurs. The mixed family reconstruction command uses this same height and rejects disagreement above 0.50 mm with its family fit. Its complete program has separate acceptance tests.

The [solver](formacad/solvers/end_height.py) fits a common tilt and two intercepts to exterior axial returns, trims residuals, checks support on both ends and compares both planes with four side silhouettes. It returns the perpendicular separation. A pitch-dependent silhouette check cannot resolve small hidden steps or common scale bias. Verify both physical end faces independently before acting.

## Fresh simulated captures

The [protocol](HEIGHT_PROTOCOL.md) was frozen locally before confirmation. All dimensions below are nominal millimetres. Truth comes from the generating recipe. New fluted designs use their historical mesh generator. The transfer panels use fresh dimensions in two separate CadQuery families tessellated by OCCT. Surface samples come only from visible rays. Framing is quantized but still sized from the scene. Pose errors are small and shared across views. There are no instrument readings or STEP accuracy claims.

Each cell gives mean absolute height error on returns and passes within ±0.50 mm over all attempts. Refusals fail. Each of the two frozen historical feedback networks contributes one attempt per design in e and f. Their raw replay explicitly enables legacy features, including registered-base and sharp-normal assumptions. Their depth tokens receive positive views and the point sample includes both sides. Translation and the changed sensor can violate training assumptions. Treat this as transfer. The [earlier comparison](CAP_HEIGHT.md) covers original conditions. Median and nearest use only the 512 new fluted training designs. Retrieval uses standardized distances between three percentile spans. Row f replaces a returned draft height with exactly the same eligible estimate as d. This is a height-only comparison.

| Rung | fluted | turned | enclosure |
|---|---:|---:|---:|
| a · Training median | 21.3831 (2/128) | 11.6248 (0/48) | 26.7920 (0/48) |
| b · Point box | 0.5039 (68/128) | 0.4568 (29/48) | 0.5666 (14/48) |
| c · Nearest box | 2.6893 (19/128) | 2.8897 (4/48) | 3.0216 (3/48) |
| d · After solver, end planes | 0.0042 (128/128) | 0.0034 (48/48) | 0.0040 (48/48) |
| e · Raw network, historical | 4.5284 (17/256) | 11.1590 (0/96) | 4.0356 (7/96) |
| f · After solver, replaced draft height | 0.0042 (256/256) | 0.0034 (96/96) | 0.0040 (96/96) |

**Raw network.** The historical heads lose to the point box, retrieval and the standalone fit on mean absolute error in every family. The two seed errors were 4.1011 and 4.9556 on fluted parts, 9.0737 and 13.2442 on turned parts, and 3.6444 and 4.4269 on enclosures.

**After solver.** All 224 complete observations returned and passed. Compared with the point box, the mean error fell by 0.4996 [0.4738, 0.5264] on fluted parts, 0.4535 [0.4259, 0.4807] on turned parts and 0.5626 [0.5306, 0.5939] on enclosures. Each panel meets the predeclared complete-capture selection rule. Replacing the draft height duplicates this result by construction. All intervals here and below resample designs 5,000 times within each family and give the central 95% of paired bootstrap means. Repeated seeds stay together. These intervals do not capture instrument bias or variation across new training runs.

## Does pooling explain the discrepancy?

The [matched probes](formacad/models/height_probe.py) each have 193 trainable parameters. Each takes five signed depth quantiles per opposing image and predicts one height. The pooled arm replaces every valid pixel by its tile's masked mean. This uses the same count and zero-filled mean information as the historical 8×8 depth tokens while retaining relative tile weights. The native arm skips that replacement. Both use the same 512 examples, two initializations, shuffle orders, L1 loss and 960 Adam steps per fit. There was no test selection. All numbers in this comparison are raw network errors.

* Fluted parts favored native resolution. Mean absolute error was 0.0845 and 0.1378 across seeds, versus 1.3576 and 0.4745 with pooling. Native minus pooled was −0.8049 [−0.9872, −0.6690]. Pass counts were 253/256 and 115/256 respectively.
* Turned parts reversed the effect. Native errors were 11.2726 and 7.1991, versus 1.6655 and 1.2796 with pooling. The difference was +7.7633 [7.2351, 8.3055]. Pass counts were 0/96 and 16/96.
* Enclosures also favored pooling. Native errors were 17.4874 and 22.8188, versus 10.0949 and 9.8667 with pooling. The difference was +10.1724 [8.8562, 11.5438]. Both missed all 96 attempts.

This intervention supports a loss of useful detail within the training family. The reversal on both transfers argues against changing resolution alone as a general fix. The probes see two end images. The historical multitask system has additional branches and different image inputs. Its original training was held fixed, so the cause of its errors remains uncertain.

## Missing ends can still fool the fit

**After solver.** Removing either whole axial image gave 448 refusals in 448 challenges. Sensor validation requires hits in every view. The harder test stripped only the outer band, down to 1.2 mm below the outward 98.5th percentile, from either axial image. Remaining returns can include walls and interior floors. Side views were unchanged. Each challenge counted even if the resulting image was empty.

The fit refused 430/448 of those challenges. **All 18 returned values were wrong** at the specified tolerance. Fluted upper loss gave 11 returns in 128 attempts with 1.5763 mm mean absolute error on returns. Lower loss gave 7 in 128 with 1.6446 mm error. Both transfer families refused every partial challenge, 192 in total. These paired disturbances reuse the same 224 designs. No thresholds changed after seeing them.

F-04 supports a deterministic review choice on complete captures only. Reject known or suspected missing end coverage and recapture. A successful fit cannot certify visibility. The study does not establish general shape recovery, safe editing or industrial accuracy.

## Reproduce privately

A separate same-host replay in the locked CPU environment reproduced all four probe states, case evidence and summaries exactly. This checks repeatability on this machine.

Use the [locked CPU environment](REPRODUCTION.md). Supply the retained Gen-42 shared study locally. The first run creates a fresh external directory. Verification rebuilds the four diagnostic regressors, compares their tensors, regenerates the observations and checks case evidence and aggregates. The historical opt-in is for evaluation only. The separate review command needs just a six-view NPZ and a fresh private output location. Since Gen-54 that command also [checks visibility](VISIBILITY54.md). This historical evaluation retains the original plane fit.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m formacad.eval.end_height "${SHARED:?}" "${RESULT:?}" --allow-legacy-priors
python -m formacad.eval.end_height "$SHARED" "$RESULT" --allow-legacy-priors --verify
python -m formacad height "${CAPTURE:?}" "${REVIEW:?}"
```
