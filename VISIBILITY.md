# Recognizing cuts when part of the image is missing

## Private release

The [generator](formacad/data/visibility.py) adds 800 synthetic editable designs with 2,000 vertical circular cuts. There are 512 training, 96 validation and 192 test designs. Every split balances square and cylindrical stock crossed with two or three cuts. Each cut is blind or through and may have a counterbore. The new layouts rotate the pattern continuously around the stock axis. This remains one procedural family.

The release fixes the nominal programs by digest. It checks normalized profile keys across all splits, the original compound release, earlier compound fixtures and the paired layout study. It verifies per-file hashes, distinct observations, masked depth and exact reference programs. The profile key ignores position, global scale, shoulder depth and order. Similar designs remain possible.

Each stored six-view simulation uses the [opposing camera](OPPOSING.md) with automatic framing, shared registration error, ray dropout and depth noise. The second condition derives from exactly those rays. A deterministic independent draw deletes an eight-pixel horizontal or vertical strip from one of the two axial images. Its starting pixel is uniform from 12 through 44 inclusive. Both validity and depth vanish in the strip. Side images are unchanged. This produces 1,600 observations from 800 designs. The missing band models a sensor outage. No physical occluder, real scanner, native history or independent scale reference was involved.

## Comparison

The [study](formacad/eval/visibility.py) reuses the [six cut controls](CUT_STUDY.md). The frozen arm loads both original fits and uses the original training pool. The expanded arm adds the new training designs to the original 512. It refits the training mode and radius threshold, expands nearest-region retrieval and retrains the same 17,572-parameter encoder twice from scratch on CPU. Seeds, optimizer, batch size and 40-epoch schedule are unchanged. More training rows mean more optimizer steps. Validation also expands. The experiment measures the combined change.

Only the new supervised rows use spatial assignment to align training and validation labels. A complete one-to-one match within 2 mm of every reference XY center is required. The threshold is an association radius for widely spaced features. The original supervision retains its original ordering. The detector and the fixed depth rules are unchanged. No reference center, missing-band location, true count or test outcome enters prediction.

All 192 test designs count in each condition. Learned rows count both fits on each design. Success requires a complete spatial match and every through and counterbore flag correct. The constant assigns its fixed sequence in observed order. A wrong count, missing prediction or misplaced center fails. Matched genus requires the spatial match and the correct number of through cuts. Neither score certifies dimensions. Risk is the fraction of wrong spatial signatures among predictions issued above a confidence threshold. A prediction with a failed association remains an issued error. Only an actual missing output or a confidence refusal can reduce coverage. Tied confidence values stay together. No policy is authorized to act.

Intervals are paired percentile bootstraps with 10,000 draws over designs, keeping both fits and both conditions together. They describe fixed models and synthetic draws. They do not capture training variability beyond these fits or establish transfer to new families.

## Results

All 512 ordinary training captures and 437/512 with a missing band qualified for new supervision. Validation retained 96/96 ordinary and 82/96 degraded captures. Including the original rows, training used 1,461 observations and validation used 274. Minimum validation cross-entropy selected epochs 23 and 29. Excluding unmatched training examples biases supervision toward successful detection. Evaluation retains them all.

The first four result columns count complete spatial signatures. The last two show matched genus and the largest confidence-selected coverage up to half of attempts, both for expanded training with the band missing. Risk is conditional on accepting a proposal at that operating point.

| Rung | Frozen ordinary | Frozen partial | Expanded ordinary | Expanded partial | Matched genus | Coverage / risk |
|---|---:|---:|---:|---:|---:|---:|
| a · Modal training signature | 7/192 | 7/192 | 7/192 | 7/192 | 44/192 | 0 / — |
| b · Radius and rear mask | 135/192 | 80/192 | 135/192 | 80/192 | 121/192 | 0.495 / 0.495 |
| c · Retrieval | 192/192 | 144/192 | 191/192 | 160/192 | 164/192 | 0.500 / 0.156 |
| d · Depth rule | 188/192 | 149/192 | 188/192 | 149/192 | 154/192 | 0.203 / 0.154 |
| e · Raw network on detected regions | 384/384 | 263/384 | 384/384 | 322/384 | 328/384 | 0.500 / 0.130 |
| f · After solver with learned tie-break | 382/384 | 293/384 | 382/384 | 304/384 | 312/384 | 0.203 / 0.154 |

**Raw network.** With the band missing, frozen fits passed 128 and 135 of 192. Each expanded fit passed 161. The gain was 15.36 percentage points, paired 95% interval 10.68 to 20.31. On ordinary views the frozen model beats b and d and ties c. On partial views it beats b and loses to c and d. With expanded training it beats b and d on both conditions. Its point estimate exceeds c by just 0.52 points in both conditions, interval 0 to 1.56. Retrieval itself improved by 8.33 points on partial views, interval 4.69 to 12.50. The evidence supports expanding representative data. A reliable advantage over retrieval remains unproven.

**After solver.** On partial views the expanded tie-break gained 1.56 points over the depth rule, interval 0 to 3.65. It trailed expanded retrieval by 4.17 points, interval 1.04 to 7.29 points behind.

**Detection limits.** On ordinary views b through f had no missing or unmatched sets. On partial views the shared detector left five designs without a prediction, issued the wrong count on 14 and missed the spatial radius on nine more. Only 164/192 sets could pass even with perfect labels. Each expanded fit missed just three of those. The constant always issued a sequence but lacked a complete spatial match on 96 ordinary and 109 partial designs. All risk curves and per-fit totals are in the private summary.

**Decision.** Improve localization under missing rays and test requesting a replacement view before increasing capacity. At half coverage the expanded network still made 25 errors among 192 accepted fit-design attempts. Keep human review.

## Reproduction

Use the [locked CPU environment](REPRODUCTION.md). Set ORIGINAL to the external root containing the original [release and fits](CUT_STUDY.md). Set PRIVATE to a separate external destination. Keep all captures, checkpoints, manifests, evidence and logs private.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.data.visibility "${PRIVATE:?}/data" --workers 4
python -m formacad.eval.visibility "${ORIGINAL:?}/data" "$ORIGINAL/study" "$PRIVATE/data" "$PRIVATE/study"
python -m formacad.eval.visibility "$ORIGINAL/data" "$ORIGINAL/study" "$PRIVATE/data" "$PRIVATE/study" --verify
python -m unittest discover -s tests -p test_visibility.py
```

Verification rechecks both releases, restores restricted local checkpoints, recomputes predictions and checks retained evidence and aggregates. It does not retrain or authenticate third-party inputs. Use a fresh destination to regenerate. Reserve new designs before further tuning.

To reproduce the detector breakdown from local evidence, use the first fit only. Both fits receive the same detected regions. This prints three counts only.

```sh
python - "$PRIVATE/study/evidence.json" <<'PY'
import json
import sys
from pathlib import Path

rows = json.loads(Path(sys.argv[1]).read_text())["expanded"]["partial"]
missing = wrong_count = misplaced = 0
for truth, issued, matched in rows:
    result = issued[0]["network"]
    if result is None:
        missing += 1
    elif len(result[0]) != len(truth):
        wrong_count += 1
    elif matched[0]["network"] is None:
        misplaced += 1
print(missing, wrong_count, misplaced)
PY
```
