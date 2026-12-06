# Gen-46 real training pool audit

**Do not admit additional real meshes for dimensional supervision on the strength of their unit tags.** None of the 1,755 distinct meshes across 57 frozen inventories has a positive scale verification flag. The five historical releases cover 166 meshes, all tagged in millimetres and explicitly marked scale unverified. Their section masks offer shape supervision. This audit adds no real training records.

## What the records support

The denominator is distinct normalized mesh keys. Repeated views and repeated release membership add no samples. The audit rejects duplicate inventory keys. It joins normalized creator credits and creator IDs transitively using the standing panel rule. For group sizes n, the effective group count is the square of their sum divided by the sum of their squares. This measures concentration under uniform mesh sampling. It cannot establish statistical independence.

| Metadata cohort | Meshes | Creator groups | Largest group | Effective groups | mm tags | m tags |
|---|---:|---:|---:|---:|---:|---:|
| All | 1,755 | 433 | 518 | 10.64 | 1,187 | 568 |
| Evaluation only | 1,056 | 242 | 357 | 7.98 | 699 | 357 |
| Other or unspecified role | 266 | 41 | 161 | 2.60 | 55 | 211 |
| Explicit training role | 433 | 152 | 65 | 25.00 | 433 | 0 |
| Pass conservative metadata screen | 229 | 39 | 36 | 17.78 | 229 | 0 |
| Present in training releases | 166 | 29 | 36 | 12.31 | 166 | 0 |
| Screened outside these releases | 63 | 12 | 17 | 5.83 | 63 | 0 |

Only the three role rows partition the inventory. Groups can recur across subsets. Scale is explicitly unverified on 1,165 meshes and unspecified on 590. Eight records have STEP metadata, all outside the explicit training role. A STEP attachment alone supplies no proof of editable history or measured scale.

**Separation.** Explicit use takes precedence over a legacy split. This matters for 918 evaluation-only meshes tagged train. The audit protects all evaluation-only and other or unspecified roles. No explicit training row intersects those protected records on the recorded creator groups, project, family, source, asset, source hash or normalized mesh key. All 166 release keys passed this check and the screen below. The original 200-member standing selection replayed in order. Unrecorded aliases, geometric near-duplicates and uses outside the supplied releases remain unknown.

**Screen.** Require explicit training intent, both training split tags, reviewed status, an empty parent list, recorded acquisition and local training permission, and denial of redistribution and weight release. Retain only the three licence labels supported by the historical aperture intake (CC BY 4.0, CC BY-SA 4.0 and MIT). This reproduces a conservative metadata subset. It does not validate underlying licences, geometry, exposure in other experiments or eligibility to combine releases. Keep separate licence releases and recheck source evidence, protected groups and duplicate grids before considering any candidate. No record is automatically promoted.

## Decision for the next collection

F-16 stays open. The largest group accounts for 21.7% of released meshes. A hypothetical cap of five meshes per creator would retain 97 of 166 and raise effective groups from 12.31 to 23.35. No sampling policy changed. Compare creator-balanced sampling against uniform sampling in separate permitted releases before sacrificing coverage. Keep the standing creator panel evaluation-only.

F-08 stays open. Prioritize new contributors with documented local training rights, native editable history, paired observations, acquisition calibration and independently measured reference dimensions. Record scale evidence separately from import units. Reserve independent creators before fitting or selecting any method.

## Local replay

Use the same ordered inputs as the standing freeze. Supply the index list, five release manifests in chronological order and the frozen panel directory through local variables. The command checks inventory and release digests against that freeze and emits aggregate JSON only. It does not read mesh payloads, authenticate a replaced store or establish that every released row was sampled by an optimizer.

```sh
python -m formacad.inspect.training_pool --index-list "$INDEX_LIST" \
  --training "$TRAIN38" "$TRAIN39" "$TRAIN40" "$TRAIN41" "$TRAIN42" \
  --standing "$STANDING"
```
