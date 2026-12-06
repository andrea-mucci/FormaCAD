# Gen-46 · Recognizing a cut and identifying which one to edit

**Keep the small models experimental. Use spatial references and require review.** Both new models recognized every ordered cut profile on 128 held-out designs. Nearest-neighbour retrieval tied them. Rotating a fresh layout exposed a problem that the original test missed. Two correctly classified holes can exchange positions in a list when their X coordinates almost coincide.

[Claude audit tracker](AUDIT_STATUS.md) remains open. Four of sixteen corrective findings are resolved within their reporting or evaluation scope. Twelve remain open. The three strengths have regression checks. These are internal assessments. No new independent sign-off was obtained.

## What changed

* [Compound training study](CUT_STUDY.md) adds 736 private synthetic programs and six-view captures with 1,840 circular cuts. There are 512 training, 96 validation and 128 test designs. Two independent 17,572-parameter transformers trained from scratch locally. The earlier axial and fluted models remain separate and frozen.
* [Review tools](REVIEW_EDITS.md) preserve observed XY coordinates alongside feature votes. One typed edit command handles axial and compound programs, shows linked changes and binds export to a specific proposal. There is no automatic assignment to a CAD feature.
* [Camera screening](ALIGNMENT.md) blocks inconsistent six-view single-bore inputs. It requests recapture. It cannot correct pose.
* [Real pool audit](POOL_AUDIT.md) checks units, recorded permissions, creator concentration and separation against the standing evaluation. No additional real mesh qualified as a verified dimensional reference.

## Feature identity under rotation

The primary study uses a deterministic depth detector and learned region labels. Its exact signature requires the count and the blind or through and counterbore flags of every cut in order. This is a limited description of operations. It cannot recover a complete editable program.

For a separate transfer check, freeze 96 fresh square or circular stocks. Each has two or three cuts in a row with small transverse offsets. Rotate that row by 90 degrees within each stock and repeat the same camera randomness. There are 192 captures on 96 paired designs. This changes layout within the same procedural family. A fingerprint guards the panel and normalized profiles exclude collisions with the release. No transfer case enters fitting.

The ordered score compares observed and nominal X order. The spatial diagnostic attaches the same predictions to observed region centroids. Only the scorer sees reference centers. It requires a one-to-one XY assignment within 2 mm per center before checking labels. This is an association radius on well-separated cuts, with 24 mm nominal spacing. It establishes no manufacturing tolerance. The constant row attaches its fixed sequence in detected order and fails spatial matching when counts differ. The unordered diagnostic ignores positions and retains multiplicity.

Every attempted design counts. Learned rows include both fits. The primary column uses the separate 128-design test. The remaining columns use the paired layout study. Entries count designs with the entire signature correct.

| Rung | Primary ordered | Horizontal ordered | Vertical ordered | Vertical unordered | Vertical spatial |
|---|---:|---:|---:|---:|---:|
| a · Training mode | 10/128 | 2/96 | 3/96 | 4/96 | 4/96 |
| b · Radius and rear mask | 95/128 | 68/96 | 45/96 | 71/96 | 68/96 |
| c · Region retrieval | 128/128 | 96/96 | 61/96 | 96/96 | 96/96 |
| d · Depth rule | 125/128 | 96/96 | 59/96 | 93/96 | 93/96 |
| e · Raw network on detected regions | 256/256 | 192/192 | 122/192 | 192/192 | 192/192 |
| f · After solver with learned tie-break | 250/256 | 192/192 | 118/192 | 186/192 | 186/192 |

Horizontal spatial counts equal horizontal ordered counts. In both orientations the constant lacked a matching count on 48/96 spatial attempts. All other rows had complete predictions and spatial matches. The executable report includes all six rows, genus counts, risk versus coverage and paired bootstrap comparisons. The scores describe these fixed fits and simulations.

On primary signatures the raw network beats b, ties c and exceeds d by 2.34 percentage points. The paired 95% interval against d runs from zero to 5.47 points. On vertical spatial signatures it beats b, ties c and beats d on the point estimate. The learned tie-break adds no exact passes over d. On both fits, 35/96 vertical designs failed the X-order comparison despite correct spatial labels. Supplying reference coordinates to an evaluator cannot resolve an ambiguous human request. The review command shows measured positions and always asks.

## Measurement and editing checks

**After solver.** On the fresh [alignment challenge](ALIGNMENT.md), the screen retained 125/128 aligned captures, one of 128 shifted captures and zero of 128 missing-view captures. The earlier simultaneous intervals covered all eight fields on 108/125 retained aligned cases and zero of one retained shifted case. Rejecting obvious disagreement leaves residual risk. Three-view inputs explicitly lack this check. Compound inspection has no calibrated registration check.

**With supplied measurements.** The typed edit replay used known programs and requested values. Each of the two schemas blocked all 32 stale confirmations, all 32 mismatched starting values, all 32 invalid dimensions and all 32 unsupported fields. Each also accepted 32/32 plausible wrong alternatives at the confirmation check when explicitly reconfirmed. This check tests consistency. It cannot establish operator intent. The new binding applies to the edit command only. The earlier measurement reply interface still requires manual source checking.

**STEP round-trip.** All 64 intended edits reopened and matched their nominal program checks. The editable programs also matched independently constructed expectations. These were scripted requests. There was no language test or human operator study.

## Frozen benchmark replays

The [Gen-45 six-row metrology tables](GEN45.md) reproduced byte for byte from fresh inference, including dimension errors relative to the box, exact operations, topology and risk curves. This replay deliberately retains the original unscreened policy. On the six-view joint criterion the raw network with measured envelope passed 70/256, beating b and c and losing to d.

**After solver.** Both neutral and learned fallback paths passed every six-view joint attempt on that reused panel. No incremental gain was observed.

**Raw network.** Fresh local GPU inference on the [standing real section panel](REAL_BENCH.md) reproduced the aggregate summary exactly across 200 meshes from 200 recorded creator groups. These are simulated views of deposited meshes. The raw field scored 0.76838 section IoU, with a 95% creator bootstrap interval of 0.74439 to 0.79192. The feedback head scored 0.75278, interval 0.72565 to 0.77887. Its paired difference was −0.01560, interval −0.02225 to −0.00977. The parent and direct heads also lost to the raw field. Keep the raw sections. This reran the section comparison only. The historical fluted recipe transfer ladder was not rerun. The new cut classifier has no compatible real labels here.

## Data and next decision

The real pool audit found no verified physical scale among 1,755 meshes. The 166 released meshes span 29 creator groups, equivalent to 12.31 equally represented groups by inverse concentration. There are 63 further metadata candidates requiring review. Explicit evaluation restrictions protected 918 meshes with misleading historical training tags. No role changed. All new training was synthetic. No private capture, manifest, weight or individual prediction belongs in Git. No paid compute was used.

Next, collect rights-cleared native histories paired with independently measured captures, reserve creators before fitting and compare retrieval against learned labels under partial visibility. Test selecting a feature by position across edits with independent operators and ambiguous targets. Preserve a refusal path. Scaling remains unjustified by these results.

## Reproduction

Use the [locked CPU environment](REPRODUCTION.md). Follow the [release and training commands](CUT_STUDY.md), then set PRIVATE to that same external root. Keep logs private. The second layout command regenerates observations and checks predictions and aggregates against the saved evidence.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.eval.layout_transfer "$PRIVATE/data" "$PRIVATE/study" "$PRIVATE/layout"
python -m formacad.eval.layout_transfer "$PRIVATE/data" "$PRIVATE/study" "$PRIVATE/layout" --verify
python -m formacad.eval.review_edit
```

Use the two metrology commands in [Gen-45](GEN45.md), the [alignment replay](ALIGNMENT.md), the sections command in [real evaluation](REAL_BENCH.md) and the [pool check](POOL_AUDIT.md) with the corresponding frozen local inputs. Do not create a replacement standing panel. A fresh installation of the 53 locked CPU packages passed dependency checks and reproduced the two-fit training summary exactly on the same machine. Existing native tools and the existing GPU environment were reused. Hosted CI was not run.

## Local checks

All 1,469 distinct CPU tests passed with zero skips. Twelve shards passed their original 1,461 tests. The runner correctly reported a discovery mismatch after eight more tests were added during execution. A supplementary 76-test run included those eight and rechecked affected modules. The union of successful IDs exactly matched fresh discovery. Ruff passed. The cut and layout replays matched retained evidence. The review CLI also ran on a camera-only input. These checks do not establish physical accuracy or independent audit closure.
