# Gen-48 · When another view helps

**Keep manual review and the retrieval baseline.** The most useful change was asking for another image when a view was incomplete. On cleanly registered repeats, both existing classifiers and nearest-neighbour retrieval recovered all cut types and positions under the test criterion. The gain depends on acquisition quality. The [audit tracker](AUDIT_STATUS.md) remains open.

## New data and fits

* [896 new synthetic designs](RECAPTURE.md) add 2,240 circular cuts. There are 576 training, 128 validation and 192 frozen test designs. Each has six initial images and two possible single-image repeats. The stock and cuts remain upright. No additional physical measurements or verified native histories entered training.
* A 497-parameter network predicts whether a repeat will improve the depth rule. A deterministic gap comparison chooses the direction. The two existing 17,572-parameter cut classifiers remain frozen.
* [Four small residual heads](BALANCE.md) trained locally on section labels from 142 permitted meshes in 23 creator groups. A separate diagnostic used the remaining 24 training-pool meshes. The standing evaluation retains its original 200 groups. A separate extension adds 24 evaluation-only groups. Neither evaluation supplies training labels.

These are separate components. There is no general language-to-CAD model here. No language result or parameter scaling claim is made.

## Cut recognition and retakes

A success needs every opening matched within 2 mm in XY, with correct through and counterbore flags. Every attempted design counts, including refusals. The last two rows pool two fits on the same 192 designs. All rows in a column use identical acquisition choices.

| Rung | Initial | Severity rule, 108 repeats | Learned policy, 108 repeats | Repeat any gap, 144 repeats |
|---|---:|---:|---:|---:|
| a · Training mode | 4/192 | 6/192 | 6/192 | 6/192 |
| b · Radius and rear mask | 106/192 | 133/192 | 137/192 | 139/192 |
| c · Region retrieval | 164/192 | 190/192 | 192/192 | 192/192 |
| d · Depth rule | 154/192 | 186/192 | 188/192 | 189/192 |
| e · Raw network on detected regions | 328/384 | 380/384 | 384/384 | 384/384 |
| f · After solver with learned tie-break | 316/384 | 374/384 | 376/384 | 378/384 |

**Raw network.** Both fits beat b and d and tied c throughout this comparison. The learned requests recovered 28 designs per fit, a gain of 14.58 percentage points with paired 95% interval 9.90 to 19.79. Compared with the equal-budget severity rule the interval includes zero. A rule tried after inspecting request directions reached 191/192 with the same budget. Confirm that comparison on new data before choosing a learned policy.

**Raw network under degraded retakes.** On the [same designs](RETAKE_STRESS.md), persistent missing pixels left each fit at 166/192. Moving only the requested image two columns reduced each to 108/192, below keeping the original. Retrieval tied each fit in both conditions. Confidence alone missed many errors.

The request command now optionally checks a replacement against the initial capture and opposing mask. It blocked all 108 two-column shifts and one aligned repeat on that reused panel. Blocked cases count as failures. On 96 additional frozen designs the check retained every aligned repeat and refused every 1 mm axial shift. It still accepted 40/96 lateral shifts of 0.5 mm and 48/96 rotations of two degrees. Verify registration independently.

## Editing and height

**With supplied measurements.** The [dimension screen](DIMENSION_SCREEN.md) compares all matched pilots, blind floors and shoulders against the supplied source. It blocks disagreement or insufficient support. Using the requested images before optional replacement screening, it issued 184/192 intended previews. It rejected every 2 mm stale pilot challenge. It still issued 167/192 previews when another pilot was wrong by 0.5 mm. That discrepancy is inside the screening limit. Correct feature labels cannot certify a drawing.

**STEP round-trip.** The stricter two-turn replay reopened 169 of 192 planned exports. Thirteen previews were refused and ten subsequent turns were unreachable. Only 83/96 sequences completed. All 83 attempted stale confirmations were blocked. All 24 plausible mistaken targets still produced alternative previews.

The [single-bore review command](UNCERTAINTY.md) now requires the initial private preview digest with every reply. It checks the camera rays, calibration, frame choice and original fit again. Old replies require a fresh preview. The digest cannot establish that an operator supplied correct measurements.

**Raw network height.** The [height replay](CAP_HEIGHT.md) reproduced 3.30001 mm mean absolute error on historical noisy fluted designs. The point box achieved 0.31895 mm. On both panels the network had greater mean error than the box, retrieval and the plane fit.

**After solver.** A separate reviewed candidate replaces height with the distance between supported end planes. On 96 historical designs its mean absolute error was 0.01532 mm. On 54 independently generated solids it returned 51 estimates, all within ±0.50 mm, and refused three enclosures. The same calculation works without a network. It relies on oriented samples of both ends and establishes no physical tolerance.

## Real section evidence

**Raw network.** The historical section replay matched its previous evidence exactly. The [new residual correction](BALANCE.md) improved mean section IoU from 0.76838 to 0.77885 on the same 200 creator groups. The paired 95% interval for the gain was 0.00431 to 0.01636. Exact agreement on component and void counts at both ends rose from 34.125% to 37.125%. Equal creator weighting reduced the overlap gain. These measurements use simulated observations of deposited meshes. They cannot establish full 3D topology or physical accuracy.

**Raw network on additional creators.** All 24 additional meshes were scored with frozen fits. Uniform correction changed section IoU from 0.82632 to 0.82200. The paired 95% interval for the difference was −0.03294 to +0.01678. Section topology agreement increased by 6.25 points, also with an interval spanning zero. Historical exposure beyond the supplied evaluation lists is unknown. Keep the raw field as the reference and default. The evidence does not support general deployment of the correction.

Four of Claude’s sixteen corrective findings remain resolved within their evaluation or reporting scope. Twelve remain open, including real-world improvement. F-17 through F-19 remain controls to preserve. This is an internal assessment.

## Verification and decision

See the linked studies for commands, denominators, controls, intervals and failure modes. The [clean snapshot procedure](REPRODUCTION.md) excludes ignored workspace files. Private datasets, manifests, per-case evidence and weights stayed outside the tracked source. No cloud compute was used.

Across the initial clean snapshot and the updated focused run, all 1,508 distinct CPU tests passed with zero skips. The initial run covered 1,502 tests. The 56-test follow-up included the later additions. Final discovery matched the union of successful test IDs. A fresh locked CPU environment reproduced the request fit’s predictions and summaries byte for byte. The locked CPU replay also verified every retained height result. Two local GPU runs reproduced the four section checkpoint hashes and all panel scores. Ruff passed. Hosted CI was not run.

Next, test independent registration references before accepting replacement images. Freeze a new panel with persistent occlusion, motion and irregular missing regions. Compare against retrieval and the simple upper-first acquisition rule. Require independent measurements for close-tolerance edits. Collect rights-cleared native designs with paired physical captures and operator-reviewed changes before claiming industrial accuracy.
