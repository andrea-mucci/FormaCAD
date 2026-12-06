# Gen-47 · Finding the right cut when views are incomplete

**Improve detection before increasing model size. Keep every edit under manual review.** Two small transformers benefited from additional training. Retrieval improved too. On partial views, each expanded fit got just one more complete design right than expanded retrieval. The strongest next opportunity is recovering missing or misplaced regions and asking for another view when the evidence is insufficient.

The [audit tracker](AUDIT_STATUS.md) remains open. Four of sixteen corrective findings are resolved within their evaluation or reporting scope. Twelve remain open. This is an internal assessment.

## Dataset and training

The [visibility study](VISIBILITY.md) adds 800 editable synthetic designs, 2,000 circular cuts and 1,600 paired observations. One view loses an eight-pixel strip in the partial condition. Both observations of a design stay together. The split adds 512 training, 96 validation and 192 test designs. The previous 512 training designs bring the nominal training pool for this task to 1,024. Region supervision requires a complete match. The expanded fits used 1,461 training observations and 274 validation observations. Every test design remains in the denominator.

Two 17,572-parameter region classifiers trained from scratch locally. The architecture is unchanged. More optimizer steps, rotated layouts, spatial label assignment for the new samples and degraded observations changed together. These fits remain separate from the earlier axial and fluted models.

Success requires every opening to match within 2 mm in XY and every through and shoulder flag to be correct. Reference coordinates enter supervision and scoring only. This test measures spatial cut identification on upright simulated stock. It cannot establish dimensional accuracy or complete program reconstruction.

| Rung | Original, ordinary | Expanded, ordinary | Original, partial | Expanded, partial |
|---|---:|---:|---:|---:|
| a · Training mode | 7/192 | 7/192 | 7/192 | 7/192 |
| b · Radius and rear mask | 135/192 | 135/192 | 80/192 | 80/192 |
| c · Region retrieval | 192/192 | 191/192 | 144/192 | 160/192 |
| d · Depth rule | 188/192 | 188/192 | 149/192 | 149/192 |
| e · Raw network on detected regions | 384/384 | 384/384 | 263/384 | 322/384 |
| f · After solver with learned tie-break | 382/384 | 382/384 | 293/384 | 304/384 |

**Raw network.** Expansion improved partial-view performance by 15.36 percentage points, with a paired 95% design bootstrap interval of 10.68 to 20.31. On both conditions the expanded network exceeds b, c and d on point estimates. Its advantage over c is only 0.52 points in each condition, interval 0 to 1.56. Both fits saw the same 192 test designs. On partial views, 56 of 62 failed fit attempts lacked a complete spatial match. Only six failed solely on labels. At 50% coverage, 13.02% of issued signatures were wrong. Confidence alone is insufficient for automatic edits.

**After solver.** The learned tie-break improved on the depth rule by three designs per fit on average in the expanded partial condition. It lost to retrieval and to the standalone classifier. See the study for topology, missing outputs, paired comparisons and risk by coverage.

## Spatial edit review

The [review command](REVIEW_EDITS.md) accepts an explicit world XY point, a dimension change, an affected count, a known editable program and six corresponding views. It checks stock bounds, complete position matching and depth-rule agreement, then shows the proposed change and linked occurrences. The reviewed digest covers the measurements and the full proposal. A new request or changed capture requires a new preview. No learned vote authorizes an edit. The older field-only route remains available without camera screening.

**With supplied measurements.** The two-turn check uses 48 fresh axial and 48 fresh compound fixtures. Requests provide the source program, current and desired dimensions and a point near a known center. The second turn captures the edited solid again. Compound group order reverses each turn. Half the compound cases edit a linked pair. The others switch between two independent openings with identical initial sizes and the same X coordinate. These scripted requests test routing. They provide no language or human usability evidence.

All 96 sequences produced both intended previews. All 96 first-turn replies failed when reused on the second proposal. In 24 of 24 deliberately mistaken first requests, pointing at the other equally sized hole produced a plausible alternative. Changing the target invalidated the original confirmation in all 24 cases. A user can still confirm the wrong proposal.

**STEP round-trip.** All 192 intended exports reopened and passed the respective kernel checks. All saved programs matched the independently specified changes. No edit was skipped. This verifies nominal persistence only.

**With supplied measurements.** On the same 192 visibility designs, the separate preview stress test supplies the correct program and an exact target. The screen proposed 188 correct changes and refused four on ordinary views. It proposed 149 correct changes and refused 43 on partial views. No wrong target appeared in the issued previews. The complete source program supplies substantial information unavailable to the classifiers above.

Each condition also includes three independent challenges of 192 attempts apiece. An 8 mm camera X shift produced zero previews. A 3 mm stock height discrepancy produced zero previews. A 2 mm error in a different pilot diameter still allowed 188 ordinary and 149 partial previews. The matcher checks the stock envelope and categorical profile, leaving individual cut dimensions unverified. Check the source against the part independently. These are development diagnostics on reused fixtures.

## Height and real evidence

**After solver, direct measurement.** The [height replay](HEIGHT.md) on 128 previously studied axial designs found mean absolute errors of 0.0054 mm with aligned opposing views, 0.1002 mm with an extra rear registration error and 0.3828 mm with only three front views. Masked spatial averaging degraded the aligned fit. The axial pipeline copies the measured height. There is no learned height gain and this experiment cannot explain the historical fluted model's errors.

The [native intake](NATIVE_INTAKE.md) scanned 11,526 local FreeCAD files. Of 7,595 byte-distinct archives, 7,451 parsed and 144 failed. Only 786 parsed archives declared a pad. The collection includes generated artifacts. No adjacent review packets were found. One synthetic packet exercised permissions, separation checks, local pad rebuilding, an edit and STEP reopening. The result still required review. **Zero real records were added to training.** No rights, physical scale or history were inferred from file presence.

**Raw network.** Fresh inference on the same 200 standing creator groups reproduced the [real section report](REAL_BENCH.md) exactly. The raw field scored 0.76838 section IoU. The feedback head scored 0.75278, a paired difference of −0.01560 with 95% creator bootstrap interval −0.02225 to −0.00977. Parent and direct heads also lost to the raw field. Retain the field. This replays the historical section task on simulated views of deposited meshes. The new classifier has no corresponding real labels. The historical fluted recipe transfer ladder was outside this replay.

## Reproduce and decide

Use the [locked environment](REPRODUCTION.md), the release and replay commands in [visibility](VISIBILITY.md), [height](HEIGHT.md), [native intake](NATIVE_INTAKE.md) and the sections command for the existing [standing panel](REAL_BENCH.md). Set EXPANDED to the external visibility study root. Run the edit checks locally with a private temporary directory.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.eval.spatial_edit
python -m formacad.eval.target_stress "${EXPANDED:?}/data"
```

All 1,485 CPU tests passed with zero skips. A focused 30-test run rechecked the changed paths and reporting contract. Ruff passed. The height and visibility replays reproduced retained evidence. Retraining both expanded fits in the separate locked CPU environment on the same machine reproduced prediction evidence and summaries byte for byte. The inspection CLI loaded the expanded pair and refused an incomplete release binding. The real section evidence also matched the previous replay byte for byte. Hosted CI was not run. All private data, records and weights stayed local. No cloud compute was used.

Next, freeze a new panel before comparing multi-view detection and targeted recapture. Measure how many failed associations become correct and how often an inconsistent source still passes. Test per-cut dimension checks against stale drawings and independent operators. Collect licensed native histories paired with calibrated physical measurements. Keep retrieval in the comparison and require a repeatable advantage on independent data before scaling.
