# Gen-50 · Consolidation and reproducibility

This release addresses the software and reproduction findings from the Gen-42 audit. It adds no model capacity. Reusing frozen studies tests equivalence. It supplies no new evidence of generalization, physical precision or safe autonomous editing.

## F-14 · Separate review from experimentation

Run `python -m formacad --help`. Six [stock review commands](PACKAGE.md) share the camera contract. The [cut runtime](CUT_RUNTIME.md) serves both review and scoring. The edit service owns target checks, evidence binding and reviewed export. The user still selects the operation and supplies an editable source for edits. This interface cannot infer a complete program across families.

Starting at those same six implementations, the [static dependency counter](scripts/check_review_imports.py) reached 194 package modules at Gen-49 and 30 here. Evaluation modules fell from 15 to zero. The count includes package initializers and function-local imports. It excludes dynamic imports and external libraries. A [regression test](tests/test_review_boundary.py) checks the boundary and compatibility.

One restricted loader now handles the axial, region, retake and residual section models. Family-specific metadata remains explicit. Invalid tensor shapes, types and nonfinite values fail before restoration. The camera reader rejects malformed headers before array allocation and limits archive sizes. Some older archives may need conversion. See the [format limits](PACKAGE.md).

F-14 remains open across the repository. Historical parent models, training caches and experimental commands retain distinct contracts. The review dependency reduction applies only to the paths measured above.

## F-15 · Reproduction checks

Use the [tracked instructions](REPRODUCTION.md) for synthetic and historical studies and the [private bindings format](SECTION_REPLAY.md) for real prediction replay. Comparisons use separately retained references. Detailed records, manifests, hashes and weights stay outside version control.

* **Historical scoring.** A clean export rescored the original two Gen-42 lineages with their retained weights. Both score files and the combined summary matched byte for byte. The historical simulator assumptions were enabled explicitly. Reused phrases remain retired for language assessment.
* **Historical fitting.** From declared upstream inputs, the tracked stages regenerated the 864-design release, both caches and both real release manifests exactly. They trained the two arms at both original seeds for 500 steps each, rescored them and passed internal lineage verification. **The original training defaults failed exact replication.** Only 624 of 1,056 saved tensors were identical. The largest absolute element difference was 0.001376 rounded. The original references remain untouched. Identical inputs and seeds were insufficient. This comparison does not isolate the particular nondeterministic operation.
* **Raw network.** Across the two arms, the largest absolute change in mean noisy height error after retraining was 0.000856 mm. This is a difference between aggregate errors on the same simulated cases. It is neither manufacturing accuracy nor an improvement claim.
* **Strict training.** Two separate CUDA runs used the same regenerated inputs, two seeds and two arms each. The [strict option](REPRODUCTION.md) requires deterministic PyTorch algorithms and sets the cuBLAS workspace before CUDA initialization. All 1,056 tensors matched in dtype and value between the two new runs. Both score payloads matched after checking and excluding run-specific checkpoint digests. The combined summary matched byte for byte. Checkpoint metadata includes elapsed time and peak allocation, which the comparator excludes. The new fits are separate from the original reference.
* **Synthetic rebuild.** An isolated CPU run regenerated 2,432 synthetic designs and five fits without access to prior runs, the home directory or the network. It generated the separate 192-design evaluation panel, repeated scoring and exercised reviewed export. All 18 compared artifacts matched the retained references byte for byte. Earlier development runs were superseded by this complete rebuild.
* **Real prediction replay.** The tracked command regenerated observations from private evaluation meshes and replayed the historical heads on 200/200 standing cases and the separate residual heads on 24/24 additional cases. Both evidence files and both summaries matched byte for byte in a clean source export. The panels use different heads and simulated observations. Neither is fresh confirmation.

All checks use this host and trusted local dependencies. The historical and real studies require private inputs. Upstream parent training, historical exploratory scripts outside these studies, hosted CI and a second machine remain outside the verified scope. No cloud resources were used.

## Replayed cut comparison

The [original scoring rules and intervals](OCCLUSION.md) apply unchanged. Correct recognition requires one-to-one positions within 2 mm and exact through and shoulder labels. Refusals count. Each policy spends 75 repeats on the same 192 designs. The first two retake columns assume a clear aligned repeat. The last combines movement and persistent missing data. Rows e and f pool two fits on those same designs.

| Rung | Initial | Learned requests | Upper first | Upper first with both disruptions |
|---|---:|---:|---:|---:|
| a · Training mode | 5/192 | 5/192 | 5/192 | 4/192 |
| b · Radius and rear mask | 77/192 | 104/192 | 111/192 | 72/192 |
| c · Region retrieval | 121/192 | 151/192 | 160/192 | 111/192 |
| d · Depth rule | 117/192 | 150/192 | 157/192 | 107/192 |
| e · Raw network on detected regions | 244/384 | 304/384 | 322/384 | 224/384 |
| f · After solver with learned tie-break | 236/384 | 304/384 | 316/384 | 216/384 |

**Raw network.** The one-design lead per fit over retrieval with clear upper-first repeats still lacks a reliable advantage. This replay provides no additional independent cases.

**STEP round-trip.** The separate scripted review reopened 122/192 drafts with clear aligned repeats and 82/192 in each disrupted condition. Each attempt used a supplied program and target. Review refusals remain in the denominator. The check compares reopened geometry and aggregate decisions. STEP bytes are outside the equality claim.

## Release decision

The locked CPU suite passed all 1,546 tests with zero skips in a clean export. A final change rejects the training-only deterministic flag during verification. All 16 targeted checks, including the amended orchestration tests and report contract, passed in another clean export. Ruff and local documentation links passed.

**Five of sixteen findings are resolved within scope. Eleven remain open.** F-15 closes for the private-script dependency of the audited study and the supported replays. We retain the failed original-default weight comparison as a limitation. F-14 remains partial.

The [audit register](AUDIT_STATUS.md) distinguishes scoped dispositions from remaining work. Independent review is outstanding. Keep manual confirmation, raw section inputs and deterministic geometry checks. Neither a smaller import graph nor identical replay establishes a neural advantage.

The next priority is F-08 and F-16. Collect reusable native designs with explicit rights, verified scale and editable history. Track unique creators, trainable programs and rejection reasons at intake. Keep evaluation-only meshes excluded. Reserve independent creators before tuning. The approved real pool remains 166 meshes across 29 groups.
