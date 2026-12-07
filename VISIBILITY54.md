# When to withhold an end measurement

**After solver, simulated captures.** The new screen withheld every wrong reading on the primary missing-end test. It preserved every complete reading. The study **missed its prespecified improvement target** because too few fresh designs failed the original check to establish a reduction above five percentage points. Keep F-07 open. A common scale error passed unchanged.

## What changed

The [protocol](VISIBILITY_PROTOCOL.md) and implementation were committed together before fresh scoring. The [solver](formacad/solvers/end_height.py) retains the original `measure` for historical replay. The supported height and reconstruction commands use `review`. It returns exactly the original estimate or asks for better evidence by refusing. Two checks use only registered camera data.

* Opposing orthographic views should see the same projected footprint when the part stays fixed. Require at least 80% common hits relative to the larger mask on every axis.
* Each side return gives an observed point in space. Evaluate both fitted end planes at that point's XY. Refuse if any point extends beyond them by more than 0.15 mm in Z.

Review records overlap and excess on returned estimates. No target geometry, learned weights, normals, or independent instrument readings enter these decisions. These are paired checks on the same solver. The separate historical estimator ladder remains in the [height study](HEIGHT_STUDY.md).

## Primary decision

**After solver.** The reference is nominal generator height. A wrong return exceeds ±0.50 mm. Count a design once if either one-sided outage gives a wrong return. Count complete correct readings lost separately. Both one-sided exact tests must pass. Abstaining on every case would fail the second.

* Fresh fluted shapes had 10/192 affected designs originally and zero under review. Reduction was 5.21 points with a one-sided 95% lower bound of 2.85 points. At least 16 reductions were needed. The reused pilot had 15 affected designs in 128, so the planning rate proved optimistic.
* Review lost 0/192 complete correct readings. The corresponding upper bound was 1.55 points, below the 2.5-point limit.
* A separate new family of OCCT slabs with two raised rails had 91/192 affected designs originally and zero under review. The descriptive lower reduction bound was 41.27 points. No complete correct readings were lost. This transfer result cannot change the primary decision.

We adopted the two inexpensive consistency checks because they catch observed contradictions without losing complete readings in this study. That is an engineering choice. No minimum improvement is established across families.

## All fresh attempts

**After solver.** Each condition has 192 attempts per family. The same designs recur. Unreturned attempts are refusals and score no correct measurement. Errors are mean absolute mm among returned readings only. An arm with zero returns has undefined conditional risk and error. Asking on everything gives zero coverage. The private aggregate includes wrong counts over all attempts, conditional risk and exact intervals over designs for each disturbance.

* **Complete.** Both arms returned all 192 correctly in each family. Errors were 0.00419 on fluted shapes and 0.00478 on rails.
* **One end partly missing.** Original fluted upper and lower losses gave eight and five wrong readings respectively, with errors 1.566 and 1.569. Original rails gave 91 wrong upper readings with error 1.808 and no lower readings. All other attempts were refused. Review refused every attempt on both families. Neither arm recovered a correct outage measurement.
* **Matched loss.** Remove the same observed upper extreme pixels from the opposite mask too. Original fluted and rail returns numbered seven and 91, all wrong, with errors 1.563 and 1.808. Review refused all fluted attempts. It returned one wrong rail reading with error 1.634. Side sampling can miss a narrow raised feature.
* **Motion.** Shift the part upward by 1 mm for rear views and redraw rear noise and dropout. Original fluted and rail returns numbered 118 and 149, with errors 1.002 and 0.999. Review returned 11 and 12, with errors 1.002 and 1.000. Every return was wrong.
* **Tilt.** Both arms refused all attempts after an additional three-degree X rotation. This shows rejection outside the upright assumption.
* **Common calibration bias.** Increasing both pitch and depth by 2% preserved every return in both arms. All 192 fluted readings and 185 of 192 rail readings were wrong, with errors 1.313 and 0.850 across all returns. The seven correct rail readings happened to remain inside tolerance. Independent calibration is essential.

The camera still uses quantized automatic framing, common nominal axes and simulated noise. The outage cut resembles the original fit's own extreme selection. Fresh fluted shapes share the original generator. Rails use separate OCCT geometry and tessellation with the same renderer. This is a test of contradictions the camera might expose. Physical accuracy, arbitrary pose and interior visibility remain unverified.

## Regression only

**After solver.** All 224 reused complete heights stayed correct. The original fit returned 18 wrong readings across 448 one-sided losses. Review refused all 448. The mixed reconstruction again passed 186/192 supported attempts and refused 32/32 unsupported controls. Its aggregate was identical to Gen-53. Preview digests changed because the measurement now records the additional checks. Use revision `050bb65` for original preview replay.

**STEP round-trip.** The mixed regression checked both exports for each of the 186 returned drafts.

The shifted opening challenge still missed six through holes among 48 drilled parts. All 48 solid controls received proposals. All 48 sealed cavities produced identical observations to their controls and also received solid proposals. End consistency does not prove topology. See [review instructions](RECONSTRUCTION.md) for the separate optional independent height check.

## Reproduction

Use the locked CPU environment and fresh external destinations. The first scoring attempt saved private evidence but could not serialize a NumPy decision Boolean. Converting interval limits to Python floats fixed serialization. The regenerated case evidence matched byte for byte. No threshold, seed or endpoint changed. Same-host verification recomputes the private evidence and summary for each study. Keep those files outside Git.

```sh
umask 077
export TMPDIR="${PRIVATE:?}/tmp" PYTHONPATH="$PWD"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m formacad.eval.end_visibility "$PRIVATE/ends" --workers 3
python -m formacad.eval.end_visibility "$PRIVATE/ends" --workers 3 --verify
python -m formacad.eval.mixed_review "$PRIVATE/mixed" --workers 2
python -m formacad.eval.mixed_review "$PRIVATE/mixed" --workers 2 --verify
python -m formacad.eval.hidden_features "$PRIVATE/openings" --fresh
python -m formacad.eval.hidden_features "$PRIVATE/openings" --fresh --verify
```
