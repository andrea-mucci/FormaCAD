# Gen-51 · Native extrusion supervision and broader mesh training

**Six of sixteen corrective findings are resolved within scope.** The new closure is F-16 for broader representation in actual training. [The audit register](AUDIT_STATUS.md) keeps ten findings open. F-08 now has a working native feature pilot. Its sketch is supplied and its observation is simulated. Keep all proposals under manual review. There is no change to the deployed model.

## What entered training

* [Shape releases](SHAPE_RELEASE.md) added 52 previously unused meshes from five additional recorded creator groups. Across separate releases the inventory grew from 166 to 218 and from 29 to 34 groups. Effective groups rose from 12.31 to 16.42. The largest share fell from 21.69% to 16.51%. Within one licence the matched fit grew from 166 to 189 meshes across 31 groups. No physical scale was verified. Nine candidates lacked supported review evidence and two repeated occupancy grids.
* [Native length supervision](NATIVE_LENGTH.md) used 16 distinct local FreeCAD pad profiles from three publisher groups. Each example pairs a nominal millimetre dimension and editable extrusion with simulated observations. The largest group supplies 13 examples. Effective groups are just 1.47. Keep this pilot separate from the mesh totals.

The mesh probes learn full normalized occupancy. On both reused evaluation panels, each new-only neural cohort lost boundary F1 to direct depth carving. The [matched comparison](SHAPE_RELEASE.md) held the architecture, licence and optimizer fixed. Adding 23 meshes improved mean raw network boundary F1 from 0.65280 to 0.65418 on the standing 200 and from 0.70036 to 0.70121 on the extra 24. Both seeds improved on both panels. Neither paired interval for exact digital topology excluded zero. Direct carving reached 0.7414 and 0.7639 respectively. Keep the geometric control. All ten mesh fits together returned 2,240 predictions across the same 224 evaluation meshes.

## Native intake accounting

Of 346 staged documents, 248 carried restrictive embedded notices and 41 fell outside the selected scope or evidence requirements. Retain 57 byte-distinct documents from seven publisher groups with explicit embedded attribution licences. Ten use CC BY 3.0, twenty CC BY 4.0 and twenty-seven CC BY-SA 4.0. A second fetch matched all archives and three retained legal texts. Keep credits, terms, review decisions, derivatives, manifests and weights private. Publisher groups approximate creators.

Four archives failed static reading. Their pad counts are unknown. Of 53 readable documents, 30 supplied at least one supported feature. Of 115 declared pads, 65 were unsupported and 50 passed isolated reconstruction and a scripted edit. The historical exclusion check removed 26 features in connected groups. Five more repeated profile signatures. This leaves 19 profiles, split before fitting into 16 training and three evaluation profiles from disjoint groups. Rebuilding the freeze reproduced the manifest and capture digests.

## Held-out nominal extrusion length

Supply the saved local sketch and direction for rebuilding. Estimate a single length from opposed simulated depth views. Both 237-parameter fits train from scratch. No independent measurement enters. The primary success count requires the predicted and edited lengths to meet the predeclared 0.50 mm nominal tolerance and both exports to pass verification. The edit increases length by ten percent. One of three captures failed the common opposed support check. Count that refusal in every row. MAE covers only the two returns. Paired entries give seeds 5101 and 5102 in order.

| Rung | Returned length MAE in mm | STEP round-trip pairs | Joint successes |
|---|---:|---:|---:|
| a · Training median | 7.2500 | 2/3 | 1/3 |
| b · Percentile box | 0.5614 | 2/3 | 0/3 |
| c · Nearest training descriptor | 3.5500 | 2/3 | 1/3 |
| d · After solver from box | 0.0070 | 2/3 | 2/3 |
| e · Raw network | 0.0102 / 0.0105 | 2/3 each | 2/3 each |
| f · After solver from network | 0.0070 / 0.0070 | 2/3 each | 2/3 each |

**Raw network.** Both fits beat b and c on observed joint successes and tied d. Against b, c and d respectively, equal-group paired success differences were +75, +50 and 0 percentage points. The corresponding descriptive bootstrap ranges were [+50,+100], [0,+100] and [0,0]. With two groups these intervals have very few possible values. No generalization claim follows.

**Untrained control.** Equal weighting of the same quantiles achieved 2/3 and returned MAE of 0.0070 mm. Learning the weights showed no useful gain here.

**After solver.** Changing the initialization produced no additional successes. The historical fluted height problem and pooling hypothesis remain separate.

**STEP round-trip.** All returned proposals preserved the tested boundary counts, inner loops, extents and volume through export. Even incorrect dimensions can pass this check. Editable JSON and both reopened STEP solids remain private. Sketch topology was supplied. There is no inferred topology score.

**Decision risk.** Removing rear support from both usable observations caused two refusals per fit. The original third case was already refused. Forced proposal coverage on the ordinary panel is 2/3. Conditional joint error is 1/2 for a and c, 2/2 for b and 0/2 for d, e and f. The only operational policy asks on all three, with zero autonomous coverage and undefined conditional action risk. No language or operator trial ran.

## Decision and next work

The same-host replay refit both seeds and matched tensors, score evidence, summaries and retained export hashes. These are local research fits. Keep the deterministic option available. The main limitation is how little independent native geometry survives review. Extend supported sketch histories and collect more protected source groups before another native comparison. For F-02, implement explicit pending conversational state and test it against context-free controls. Independent human writers and disjoint designs are still needed for closure.

## Verification

A clean export passed all 1,565 locked CPU tests with zero skips. After the final prior-cohort guard and downloader changes, 34 focused tests passed in a second export. Ruff passed. A fresh download reproduced the native freeze. The mesh replay matched all 76 files byte for byte. Both replays used the same host. No cloud resources were used. Only implementation, tests and aggregate documentation enter version control.
