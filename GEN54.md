# Gen-54 | When to withhold a reconstruction

[Audit tracker](AUDIT_STATUS.md) · [Review a draft](RECONSTRUCTION.md) · [Visibility](VISIBILITY54.md) · [Paired transfer](TRANSFER54.md) · [Real meshes](REAL54.md) · [Physical pilot](PHYSICAL54.md)

**Nine of sixteen corrective findings remain resolved within scope.** F-07, F-09 and F-12 stay open. The new checks reduce some wrong proposals and expose others. No independent physical panel qualified. No larger model was trained. Claude has not reviewed these dispositions.

## F-07 | A consistent set of views can still be wrong

The supported height and reconstruction commands now check the overlap of opposing masks and whether observed side points extend beyond the fitted ends. These checks can withhold a result. They cannot correct calibration, recover a hidden surface or establish the identity of a specimen.

**After solver.** On 192 fresh fluted designs, the number with a wrong reading under either one-sided outage fell from ten to zero. The one-sided lower improvement bound was 2.85 percentage points, below the prespecified five-point target. On 192 additional raised-rail designs the count fell from 91 to zero. Review refused every one-sided outage. All 384 complete readings stayed correct. A matched outage still fooled one rail. See the [protocol and adverse results](VISIBILITY54.md).

**After solver, regression only.** The mixed reconstruction replay again passed 186/192 supported designs and refused 32/32 unsupported controls. Six of 48 exposed holes were still missed. All 48 sealed cavities produced the same observations as solid controls. Never infer a solid interior from agreement alone.

**STEP round-trip.** Both exports reopened on each of 186 returned drafts. This checks persistence.

**With supplied measurements.** The reconstruction command accepts independent source height and interior count records separately or together. It rejects conflicting counts, inadequate declared detection limits and height intervals outside tolerance. Changing or dropping evidence invalidates that measured confirmation. Ordinary unmeasured drafts remain available. Check which evidence appears in the preview. No automatic approval is available.

**With simulated supplied measurements.** In a separate 96-design challenge, truthful bounded height readings withheld every wrong proposal under a shared camera scale error. An instrument sharing that error let all 94 wrong proposals through. Two designs were already refused. This tests the decision rule under explicit assumptions. It provides no physical calibration evidence. Interior file checks have synthetic tests only.

## F-09 | Keep the original geometry

The [whole-solid study](REAL54.md) scored all 431 remaining eligible meshes from 92 recorded creator groups. Observations were simulated on deposited designs. Two frozen model lineages each saw six conditions. We averaged within mesh and then within creator. The intervals below resample creators. Two repeated reference grids remain in the denominator. No exact training-grid collision was found.

**Raw network.** The unchanged occupancy field scored 0.78753 mean end-section IoU. Its complete 32³ grid matched all three digital topology counts in 23.75% of the creator-weighted comparisons.

**Learned correction.** Uniform residual correction raised end-section IoU to 0.79998. The paired gain was 1.25 percentage points with a descriptive 95% interval of 0.67 to 1.84 points. Its lower bound misses the one-point practical margin. Boundary F1 over the whole grid improved by only 0.00070. Exact component, tunnel and cavity count agreement rose to 24.00%. The paired change was +0.25 points with an interval from −0.43 to +0.95. Corrections lost previously correct counts in 0.65% and recovered them in 0.90% of comparisons. Equal counts can still hide misplaced features.

The creator-balanced head is worth testing prospectively. Its exploratory topology gain was 0.70 points, but it also broke some correct cases. Neither correction should overwrite the original field. Treat improved sections as review candidates only.

Of 231 eligible groups, 224 were already in the two named panels. Three more had historical exposure. The remaining four overlapped previously seen families. No group qualifies for independent confirmation under this screen. A separate standing-panel variance estimate suggests **148 fresh groups** for the section endpoint under the stated effect assumptions. That estimate cannot establish physical accuracy or topology safety.

## F-12 | Count designs and creators once

A [separate pilot and confirmation](TRANSFER54.md) used fixed camera framing, two new OCCT spacer families, independent noise draws and unknown registration errors. We fixed the number of designs before confirmation. Both complete captures must meet ±0.50 mm. Repeated captures, six conditions and multiple model fits never increase the independent sample count.

**Depth box.** Two of 786 fresh designs passed both times. The percentile rule overestimates height on these broad planar ends.

**Robust span.** A simple median near each end passed 786/786.

**After solver.** Both the original and reviewed planes passed 786/786. The improvement over the percentile box exceeded the ten-point design target. There was no pass-rate gain over robust span. With the central strip missing, review refused all 786, including 41 previously correct returns. Under rear motion it returned 82 wrong heights and refused the rest. Under a common 4% scale error it returned 786 wrong heights. With extra tilt it refused all 786. These outcomes limit the complete-view result to the tested conditions.

The [physical study](PHYSICAL54.md) requires advance enrolment, disjoint pilot and confirmation groups, independent instrument evidence, repeated observations, explicit outages and separate references. A failed attempt stays enrolled. At least 12 distinct pilot creators with usable paired captures and height evidence across a panel of at least two families are needed before planning confirmation. The physical sample size must be calculated from that pilot. The 786 simulated designs cannot supply it. A synthetic end-to-end exercise verified the collection and replay commands. Zero physical specimens contributed to the reported results.

## Reproduction and next decisions

The linked reports give the commands, denominators, controls, uncertainty and failure details for each endpoint. The [six-rung recipe comparison](BASELINES.md) concerns a different output space. These tests isolate visibility decisions, height estimation and residual changes to a fixed occupancy field. They make no new learned recipe, language, supplied precision or industrial tolerance claim.

The clean locked CPU suite passed 1,618 tests with zero skips. Dependency checks and Ruff passed. The visibility, mixed reconstruction, opening, spacer and supplied-height studies matched on local replay. The whole-solid replay changed from five workers to four and matched every retained score and aggregate.

Keep private evidence, manifests, logs, weights and per-case scores outside Git. Only aggregate results and synthetic test fixtures accompany the code. All work ran locally. No cloud resources were used. The eight review commands reach 39 package modules and zero evaluation modules.

1. Collect the physical pilot with independent calibration and a documented motion challenge. Verify that logs belong to the same specimen even when two camera digests match.
2. Reserve fresh creator groups before evaluating corrections again. Keep topology losses visible and score the entire solid. Never promote evaluation-only examples into training.
3. Test whether independent operators notice stale evidence, shared bias and hidden features before export. Continue manual review while F-10 remains open.
