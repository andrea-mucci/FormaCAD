# Do section corrections preserve the rest of the solid?

## Protocol fixed before scoring the remainder

**Keep the original field output available.** Reuse both frozen lineages and the unchanged, training-selected threshold, uniform and creator-balanced heads in [the section study](BALANCE.md). No fitting, selection or deployment change. The raw comparator here is the unchanged learned field. All observations are simulated on deposited meshes.

Use every eligible evaluation-only mesh with explicit local permission outside the standing and extra panels. Apply the existing standing identity and alias screen across the same 57 inventories. No replacements. Mark failed preparation and exact training-grid collisions as failed attempts with zero scores in every arm. Preserve duplicate evaluation grids in the denominator and count them. Treat any group sharing a recorded family with an exposed design as exposed for confirmation. This is a regression stress test. It cannot confirm independent transfer.

Primary comparison is uniform correction minus unchanged field on mean end-section IoU at the network's requested slices, matching the original scoring rule. Also measure exact section counts. For a separate 3D check replace only the first and last occupied slices in each thresholded parent grid with the arm's masks. If fewer than two distinct slices exist retain the unchanged grid and count the fallback. Never use reference locations for placement. Measure six-neighbour boundary F1 across the entire solid, exact digital component, tunnel and cavity counts together, and how often correct topology is lost or recovered. Re-extract the resulting ends to catch empty replacements. These normalized 32³ grid tests cannot certify the original mesh or physical scale.

Average six conditions and two lineages per mesh before giving each recorded creator equal weight. Use 10,000 paired creator bootstrap draws with seed 4301. Intervals are descriptive 95% percentiles conditional on the two fits. Other contrasts are exploratory. No section result alone can authorize overwriting raw geometry.

## Independent confirmation target

The standing pilot has 200 groups and paired standard deviation 0.04340 on the primary contrast. Define one absolute IoU point as the minimum useful margin for this study. To distinguish a true two-point gain from that margin with about 80% power at one-sided 2.5%, a normal approximation gives ceil(((1.960 + 0.842) × 0.0434013 / 0.010)²) = 148 fresh groups. Require the lower paired bound above one point. Freeze one mesh per new group and count failed attempts. This target assumes comparable variability. It does not power a topology safety claim. Physical captures need their own pilot. Neither the standing panel nor the remainder supplies any of those 148 groups.

## Exposure and scope

Of 1,056 evaluation-only meshes, 655 across 231 recorded creator groups meet the existing eligibility screen. The standing and extra panels already used 224 of these groups. Among the seven remaining groups, three appear in historical evaluation lists. Each of the other four shares at least one recorded family with an exposed design. We exclude the entire group from independent confirmation in either case. Family tags can be broad. This rule does not assert that every design was previously scored.

The remainder contains 431 meshes from 92 groups. These meshes are disjoint from the two named panels by normalized mesh key. They are eligible for local evaluation only. None enters training. Aliases outside the records, duplicates under transformations and other historical exposure are unknown.

The test uses the original six simulated observation conditions and their registered frame. The field predicts occupancy from those observations. Its raw sections are the two extreme occupied planes at probability 0.5. The threshold control changes only the end decision cutoff. Both learned corrections use the same parent evidence. The full-solid replacement is an evaluation intervention. It does not infer new interior structure or establish a physically correct surface. Betti counts ignore where errors occur. A rasterized reference can itself lose thin walls or openings.

The fluted recipe ladder has no shared output on this task. No numerical fitting, supplied dimensions or STEP round-trip contributes to these results.

## Results on the remainder

All 431 attempts scored. No capture failed, no training-grid collision occurred against the five releases, and no single-slice fallback was needed. Two records repeated an earlier grid within this remainder. The largest creator group contributed 76 meshes. Each group gets one vote.

**Raw network results.** Mean section IoU with 95% creator intervals and exact section topology rates follow. The topology rate requires matching both ends' material component and enclosed void counts.

* Unchanged field scored 0.78753 [0.76126, 0.81242] with 37.69% exact sections.
* The threshold control scored 0.78728 [0.76108, 0.81196] with 37.35% exact sections.
* Uniform correction scored 0.79998 [0.77247, 0.82599] with 42.71% exact sections.
* Creator-balanced correction scored 0.79733 [0.77033, 0.82295] with 42.30% exact sections.

Uniform correction beat the unchanged field here. Its paired gain was 0.01246 [0.00671, 0.01837]. Both lineages improved, by 0.01332 and 0.01160. The lower bound falls short of the prespecified useful margin. Balanced correction gained 0.00981 [0.00504, 0.01484]. The earlier 24-group result remains a failed replication.

**Whole-solid checks on the same network outputs.** Re-extracting the extreme occupied planes after replacement gives section IoU 0.80434 for uniform and 0.80160 for balanced. An emptied end can move the measured section inward. Neither of these secondary values replaces the primary endpoint.

* Unchanged field reached boundary F1 0.84554 and 23.75% exact digital solid counts.
* Changing the cutoff reached 0.84557 and 23.65%.
* Uniform replacement reached 0.84624 and 24.00%. Paired boundary F1 increased by 0.00070 [0.00034, 0.00106]. Exact digital solid counts changed by +0.25 percentage points [−0.43, +0.95].
* Balanced replacement reached 0.84621 and 24.45%. Paired boundary F1 increased by 0.00067 [0.00039, 0.00094]. Exact digital solid counts increased by 0.70 points [0.21, 1.30]. This secondary comparison has no adjustment for multiple tests.

Across 5,172 correlated predictions per arm, uniform replacement broke previously correct solid counts 30 times across 21 meshes and recovered them 43 times across 29 meshes. Balanced replacement broke 24 across 16 meshes and recovered 44 across 29. The threshold control broke 11 and recovered five. These raw event counts weight larger groups more. A mesh can contribute to both directions.

**Decision.** A better end mask offers little evidence about the interior. Keep the unchanged field as default. Never silently replace it with a corrected solid. F-09 remains open pending independent creator replication and physical references.

## Reproduction

Use the private [section replay bindings](SECTION_REPLAY.md) and locked CPU environment. The command reads the inventory list, five training releases, standing and extension panels, residual study and ordered parent checkpoints. Relative paths resolve beside the bindings file. Use fresh private directories outside Git. Keep all captures, names, case scores and manifests there.

```sh
umask 077
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
set -- "${BINDINGS:?}" "${PRIVATE:?}/cache"
python -m formacad.eval.solid_sections "$@" prepare --workers 3
python -m formacad.eval.solid_sections "$@" screen
python -m formacad.eval.solid_sections "$@" score "$PRIVATE/results" --workers 5
python -m formacad.eval.solid_sections "$@" score "$PRIVATE/results" --workers 4 --verify
```

Preparation freezes the panel before constructing captures. Scoring rebuilds the selection, verifies the stored inputs and checkpoints, and rejects changed bindings. Verification repeats inference and compares all per-case scores and summaries. It reuses the same prepared captures. This assumes trusted local storage. Worker count affects memory use. One worker is the default.

The four-worker CPU replay matched the five-worker run on every retained score and aggregate. The two earlier single-worker attempts were stopped for runtime before producing results. All scored arms and cases remained as specified in the original protocol.
