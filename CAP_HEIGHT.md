# Height from opposite end faces

Use the distance between supported end planes when reviewing an upright fluted draft. Preserve its original height estimate for comparison. If either end is missing, obtain another measurement. This is a geometric estimate. No new network was trained for height.

## What the estimator can see

The [fit](formacad/solvers/cap_height.py) uses oriented surface points in mm. Centering eliminates any assumed base elevation. Samples with a vertical normal component above 0.9 in magnitude and the expected sign near each extreme are candidates. Both planes share slopes. Each requires at least 12 spatially distributed samples. The fit removes large residuals, checks pose, conditioning and separation, then returns the perpendicular distance. The input must sample both end faces. A narrow ledge, missing extreme or misleading parallel internal face may defeat these checks.

The [review command](formacad/cli/review_height.py) compares a private historical draft with the **original input capture** bound in its review record. It writes a separate height candidate and retains the original record. It checks nominal fluted mesh construction. It cannot update prior exports, verify an operation sequence, establish a world datum or approve an edit. Check dependent floor fractions and shape changes manually. Use trusted local files.

## Frozen diagnostic

The first panel reuses all 96 historical noisy fluted observations and both frozen feedback fits. The second reuses the 54 [independent designs](BENCH_V1.md), 18 per family. OCCT tessellates each solid. The original perturbed sensor applies pose error, dropout, noisy rays and perturbed normals. This replay additionally applies independent Gaussian noise with 0.10 mm standard deviation to each point coordinate. Surface samples include normally hidden faces. Neither panel consists of physical scans. Both were examined in earlier studies.

The two neural rows count two fits per design. The other rows count each design once. Each cell gives **height MAE in mm over returned estimates** and **passes within ±0.50 mm over all attempts**. Only the plane fit refused cases, on three enclosures per application. This ladder isolates height. Rows d and f use the new plane solver. See the [historical ladder](GEN43.md) for the generator-specific inverse solver and complete shape metrics. The historical network requires explicit consent to replay its registered simulator features. The new plane fit consumes neither a zero base nor an exact-normal flag.

| Rung | Historical | Independent |
|---|---:|---:|
| a · Training median | 21.90841 (0/96) | 30.48271 (2/54) |
| b · Point box | 0.31895 (96/96) | 0.59068 (21/54) |
| c · Retrieval | 2.42324 (10/96) | 4.44567 (7/54) |
| d · After solver, planes alone | 0.01532 (96/96) | 0.01628 (51/54) |
| e · Raw network | 3.30001 (20/192) | 8.73686 (2/108) |
| f · After solver, replace draft height | 0.01532 (192/192) | 0.01628 (102/108) |

**Raw network.** Height MAE exceeds b, c and d on both panels. The historical head has a limited output range. Some independent plates fall outside it. This comparison tests deployment mismatch and cannot isolate the effect of pooling.

**After solver.** Relative to the box on matched designs, the plane fit reduced MAE by 0.30362 mm on 96 historical designs (paired 95% interval 0.29080 to 0.31633) and by 0.57962 mm on 51 independent returns (0.51943 to 0.64184). Intervals resample designs 5,000 times. Independent passes were 18/18 plates, 18/18 turned parts and 15/18 enclosures. Replacing a draft height copies exactly the same estimate. Dropping all downward-facing candidates triggered refusal on all 150 designs by construction. It leaves no test of misleading partial support.

This mitigates F-04 for a supported measurement route. Historical raw predictions are unchanged. No evidence here shows learned dimensional superiority, physical accuracy or a causal explanation of the historical errors.

## Reproduce

Use the [locked CPU environment](REPRODUCTION.md). SHARED holds the private historical shared study. REVIEW and CAPTURE are the original draft review JSON and corresponding input NPZ. Use fresh external output directories.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m formacad.eval.cap_height "${SHARED:?}" "${RESULT:?}" --allow-legacy-priors
python -m formacad.eval.cap_height "$SHARED" "$RESULT" --allow-legacy-priors --verify
python -m formacad.cli.review_height "${REVIEW:?}" "${CAPTURE:?}" "${CANDIDATE:?}"
```
