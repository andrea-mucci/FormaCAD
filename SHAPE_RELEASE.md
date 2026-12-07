# Additional shape supervision from reviewed local inventories

**The private pool grew by 52 distinct meshes from five additional recorded creator groups. All 52 supplied full occupancy labels in new local fits.** The new records come from previously inventoried geometry. No download, new human clearance or physical measurement enters this result. These probes are separate from native program training. No deployed checkpoint changed.

## Eligibility and concentration

Start with the 1,755 distinct normalized meshes across 57 indexes in the [pool audit](POOL_AUDIT.md). Of the 229 passing its conservative metadata screen, 166 already appear in the five historical training releases. Of the remaining 63, nine lacked a supplied Git review packet in the supported format. Keep those nine outside this release. Replay the retained approval, publisher policy, pinned Git tree, reviewed licence text, attribution, original bytes and mesh metadata on the other 54. The local evidence store and earlier review decisions must be trusted. Reject contradictory inputs.

Protect all non-training roles even where a historical split says train. Recheck historical identities, connect recorded creator aliases transitively and screen the proposed additions for similar sampled surface signatures against all other inventories and one another. No proposed addition failed those checks. Reject two exact normalized occupancy grid collisions. Compare against the old releases, both frozen evaluation panels and earlier admissions in deterministic mesh order. No rejected item was substituted. Unrecorded aliases, transformations and unobserved duplicates can still escape these checks. These groups approximate publishers and contributors. They cannot prove independent human authorship.

All 218 mesh records in the resulting inventory have unverified physical scale. Millimetre tags are insufficient for dimension supervision. The inventory spans separate licences. Redistribution and weight release remain denied. Every new release retains attribution privately.

| Scope | Meshes | Groups | Largest group share | Effective groups |
|---|---:|---:|---:|---:|
| Five historical releases | 166 | 29 | 21.69% | 12.31 |
| Additions across separate fits | 52 | 5 | 32.69% | 4.12 |
| Combined inventory | 218 | 34 | 16.51% | 16.42 |
| New CC BY 4.0 alone | 15 | 1 | 100% | 1.00 |
| New CC BY-SA 4.0 alone | 23 | 2 | 73.91% | 1.63 |
| New MIT alone | 14 | 2 | 64.29% | 1.85 |
| Expanded CC BY-SA 4.0 fit | 189 | 31 | 19.05% | 13.94 |

Effective groups equal the inverse sum of squared mesh shares by group. No model combines different licences. The matched expansion adds two groups within the BY-SA fit. The smaller releases remain highly concentrated. The original 1,755-item inventory distribution is unchanged.

## Measurement

Use each mesh's complete 32³ normalized occupancy grid. Frame the three registered synthetic depth images using the existing point extrema and camera metadata. This access to exact registration and sampled surfaces limits transfer. For each voxel, sort its three signed distances behind the observed surfaces, in voxel units, floored and clipped to the interval from −32 to 31. A missing ray maps to −32. Direct carving keeps voxels behind all three observed surfaces. Both arms get the same information.

Fit a 61-parameter neural classifier from scratch on the three values divided by 32. Use one hidden layer of 12 SiLU units, a scalar logit and a zero decision threshold. Compress identical inputs into weighted positive fractions. Minimize full voxel binary cross entropy over 200 Adam steps at 0.035, separately with seeds 5101 and 5102 per cohort. No panel scores select checkpoints. The matched BY-SA fits use exactly the same model and optimization. The expanded fit includes all 166 historical meshes and all 23 new BY-SA additions. These historical rows include the earlier diagnostic training split, which is never scored here.

Evaluate the reused standing 200 and extra 24 separately, one mesh per recorded creator group in each. Every arm scores every mesh. Invalid inputs abort the study. Compare exact boundary voxel F1 using six-neighbour erosion and exact agreement of all three digital Betti counts using six-connected material and 26-connected void. This topology measure can miss differently located errors. It measures the discretized target. Neither number establishes CAD accuracy. These are raw network and direct geometric control results. No solver, supplied measurements or STEP round-trip enters them. The fluted recipe ladder has no common output here.

Average the two seed scores within each mesh. Report paired differences with 95% percentile intervals over 10,000 creator resamples, seed 4301. The intervals condition on these fits and have no multiplicity correction. Both panels have been reused. Treat them as regression evidence.

Direct carving reached boundary F1 0.7414 and exact digital counts on 112/200 standing meshes. On the extra panel it reached 0.7639 and 16/24. The three new-only raw network fits all lost boundary F1 on both panels. Standing losses were 0.0778 for BY, 0.0669 for BY-SA and 0.0714 for MIT. Extra losses were 0.0586, 0.0516 and 0.0540 respectively. All six paired intervals exclude zero. These fits vary simultaneously in sample count and geometry. No licence effect can be inferred.

### Does adding the 23 compatible meshes help?

On the standing panel, mean raw network boundary F1 increased from 0.65280 to 0.65418. The paired gain was 0.00138 [0.00110, 0.00168]. Exact digital count agreement increased from 52.00% to 52.50%, a difference of 0.50 percentage points [−1.25, 2.25].

On the extra panel, mean raw network boundary F1 increased from 0.70036 to 0.70121. The paired gain was 0.00085 [0.00027, 0.00153]. Exact digital count agreement increased from 64.58% to 66.67%, a difference of 2.08 percentage points [0, 6.25].

Both seeds improved boundary F1 on both panels. The gains are small. The expanded raw network still lost 0.08727 [0.07333, 0.10192] against carving on the standing panel and 0.06271 [0.03129, 0.09905] on the extra panel. Keep direct carving as the stronger control for this task. No evidence here supports deploying the probe. The comparison changes both the mesh count and the represented contributors, so it cannot isolate a causal effect of diversity.

All ten fits produced all 2,240 predictions across the two panels. Seed pairs share designs. The evidence supports broader training representation under the recorded identities for F-16. Scale remains unverified, publisher concentration persists and the task supplies no physical confirmation for F-09.

## Replay

Use the ordered [standing inputs](REAL_BENCH.md) and the verified [section replay](SECTION_REPLAY.md) caches. The private bindings file is a JSON array. Each object supplies the inventory parent directory exactly as recorded in the index list under `root`, the retained publisher policy file under `policy` and the corresponding Git commit and tree evidence directory under `evidence`. Supply one entry per retained Git release, six in this run. All inputs and outputs must remain local. Choose a fresh output outside Git.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m formacad.eval.shape_calibration \
  --index-list "$INDEX_LIST" --standing "$STANDING" \
  --training "$TRAIN38" "$TRAIN39" "$TRAIN40" "$TRAIN41" "$TRAIN42" \
  --cache "$REPLAY/cache" --extension "$EXTENSION" --extra "$REPLAY/extra" \
  --bindings "$BINDINGS" --output "$PRIVATE_OUTPUT"
```

The command emits aggregates. It writes private source decisions, credits, training arrays, per-licence manifests, weights, per-case evidence and summaries outside version control. The historical and expanded arms reference the original five releases for their old rows. Retain those releases and the local input bindings for replay. Checksums detect accidental change within trusted storage.

A second local run through the command entry point reproduced all 76 files byte for byte, including the ten weight archives, private evidence and summaries. Both runs used the same host and retained source store.
