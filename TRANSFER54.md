# Paired height transfer protocol

Freeze before the pilot. The primary endpoint is a usable height on **both** the initial and repeated captures. Each must be within 0.50 mm including the independent reference error bound. Missing evidence, missing images and refusals fail. Compare the original opposing-plane fit against a depth box (99th percentile upper minus first percentile lower). Both see the same rays. Also show the stronger robust camera span. Stress conditions and family breakdowns are descriptive. A new review screen, if available, is exploratory. No edits or automatic approval.

A ten percentage point increase in joint success is the smallest effect worth designing this study to detect. This is a project choice. Plan for 80% power against zero with a two-sided exact paired sign test at 5%. Use the larger of 0.10 and the pilot's one-sided 95% exact upper bound on discordance. Search even sizes from 24 upward, averaging conditional rejection probabilities over the binomial discordance count. This is planning under an assumed alternative. Power to prove a gain *above* ten points is lower. Report both discordant counts and a conservative 95% interval by subtracting simultaneous exact binomial bounds. Only a lower bound above ten points establishes practical superiority. Each independent design or physical creator gets one vote.

Simulation uses 32 pilot designs then exactly the planned number of disjoint designs, alternating hexagonal and open ring spacers. Independent streams start at 54031000 and 54041000. Build with OCCT, tessellate independently of inference, translate and yaw randomly inside a fixed 96 mm frame. Add registration jitter, dropout and depth noise. In separate arms hide the central strip of the upper view, move the part 0.9 mm between front and rear, multiply all metric readings including pitch by 1.04, or add six degrees of unknown tilt. The reference is nominal axial length. No training or physical claim follows. A fresh physical pilot must determine its own size. Do not substitute the simulated plan.

The pilot used 32 distinct spacers. All 32 favored the planes over the percentile box on the two-capture criterion. The robust span also passed all 32. The discordance assumption is 1.00 and the fixed confirmation size is **786** (393 per family, planned power 0.8013). The reviewed screen is secondary. Count complete upper-view loss as a failed capture. This rule was needed during pilot construction when the central strip covered all returns. No confirmation outcome informed it.

## Confirmation

The frozen implementation and sample count were recorded in revision `6ba601a`. The simulator constructs two separate profiles, translates them in all three axes, rotates around Z and renders both sides of three axes. Resolution is 64 pixels per side, with 62 nominal pixels spanning the 96 mm frame. Each complete acquisition has its own registration perturbation, 5% dropout and 0.10 mm Gaussian depth noise. Stress arms share the initial random stream. A new shape family still shares the renderer. Only the six camera arrays reach inference. Nominal CAD dimensions are the reference.

There were 393 hexagonal and 393 open ring spacers. Each design contributes one paired outcome. Both captures must pass ±0.50 mm. All methods are deterministic. There is no trained height head, voxel overlap score, supplied reference at inference or STEP precision claim in this comparison. See the [historical ladder](HEIGHT_STUDY.md) for the separate learned comparison.

**Depth box.** Two designs passed twice, one per family. Initial and repeat mean absolute errors were 0.63764 and 0.63827 mm.

**Robust span.** All 786 passed twice. Initial and repeat errors were 0.01015 and 0.00997 mm. This baseline uses the existing median near each outer cap.

**After solver.** The original and reviewed fits each passed twice on 786/786. Initial and repeat errors were 0.00618 and 0.00595 mm. The fit won 784 pairs against the percentile box and lost none. The remaining two tied. Gain was 99.75 percentage points with the planned pooled interval [98.41, 99.98]. The strong span comparison had **zero discordances**. The additional fit did not improve the complete-capture pass rate over that simpler measurement.

The pooled calculation treats draws as exchangeable. As a sensitivity check for the fixed equal family allocation, form exact two-sided binomial intervals at 98.75% for each of the four family-by-direction discordance probabilities. Subtract opposite endpoints within family and average the two pairs of limits. This gives simultaneous coverage of at least 95% under within-family independence. The gain over the box lies between 96.91 and 100.00 points after rounding. Against robust span the corresponding interval is ±1.28 points. Neither interval transfers to untested families or instruments.

## Failures on those same 786 designs

Each bullet counts all 786 attempts. No condition adds independent designs. A refusal contributes zero correct heights. Asking on all attempts gives zero coverage and undefined conditional risk.

* **Partial view.** Removing the central 36 columns left 384 upper views completely empty. The box passed 192 of 402 returned readings. Robust span passed 395 of 402. After solver, the original fit passed 41 of 41 returned readings. The reviewed fit refused every attempt, sacrificing those 41 correct results.
* **Rear slip.** The box passed all 786 because the imposed shift partly cancelled its usual overestimate. Robust span missed all 786. After solver, the original fit returned 627 wrong heights. Review reduced that to 82 wrong heights with 704 refusals. Conditional error risk remained 100%.
* **Shared 4% scale error.** Every method returned all 786 and missed tolerance on every attempt. After solver, reviewed mean absolute error reached 1.19479 mm.
* **Additional six-degree tilt.** Both simple measurements missed tolerance on all 786. After solver, both fits refused all 786. No pose recovery is demonstrated.

## Independent source check on the supported route

This is a separate exploratory simulation of 96 new supported designs, 32 per family. Each runs with and without a 4% common scaling error. Each arm uses the same part and edit. Only source height is scored. The [optional check](RECONSTRUCTION.md) compares the recovered dimension with a separately supplied interval. The challenge exercises the numerical decision. File binding, changed evidence, reply invalidation and checked export have separate tests.

**After solver.** Aligned reconstruction returned 94 correct heights and refused two. Miscalibrated reconstruction returned 94 wrong heights and refused two.

**With supplied measurements.** A simulated independent reading adds uniform noise within ±0.05 mm to nominal height. Its declared bound is 0.05 mm. The check preserved the 94 correct returns on aligned data. It withheld every miscalibrated proposal. In that arm coverage fell to zero. This follows from the assumed truthful bound. When the purported independent instrument shares the same 4% calibration error but still declares the small bound, all 94 wrong results pass. An incorrect attestation defeats this check. No instrument was used.

## Reproduction

In the locked CPU environment, use a fresh private destination. The confirmation command first recomputes and verifies the pilot. The separate [physical protocol](PHYSICAL54.md) uses one creator per specimen and refuses a sample plan until at least 12 pilot specimens have a height reference and both primary scans. All enrolled failures still count. Preserve the scoring revision with that plan.

```sh
umask 077
export TMPDIR="${PRIVATE:?}/tmp" PYTHONPATH="$PWD"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m formacad.eval.spacer_transfer "$PRIVATE/transfer"
python -m formacad.eval.spacer_transfer "$PRIVATE/transfer" --confirm
python -m formacad.eval.spacer_transfer "$PRIVATE/transfer" --confirm --verify
python -m formacad.eval.height_reference "$PRIVATE/reference"
python -m formacad.eval.height_reference "$PRIVATE/reference" --verify
```
