# Gen-49 · Which changes survive independent checks?

**Keep retrieval, prioritize upper views when planning a fixed batch, and require manual review.** The simple allocation rule beat the learned request policy on fresh simulated occlusions. Neither cut classifier established a reliable advantage over retrieval. Increasing the model size would leave several measured failure modes untouched.

The [audit tracker](AUDIT_STATUS.md) still has twelve open findings. Four are resolved within their measurement or reporting scope. This is an internal assessment. No independent sign-off or industrial tolerance is claimed.

## New evidence and training

Two evaluation panels add 320 synthetic designs. The first has 192 rotated layouts with 480 cuts. The second has 128 designs for camera motion. Both remain outside training. Each tests a familiar upright stock family. Repeated images, perturbations and model seeds share designs. No new physical specimens, independently authored instructions or verified native histories entered training.

The [CPU rebuild](REPRODUCTION.md) regenerates the three earlier synthetic releases and trains five small fits from scratch at their original sizes. These are replication runs. The comparisons below use frozen models. All private inputs, weights, manifests and case records remain local. No cloud compute was used.

## Acquisition and reconstruction

The [full comparison](OCCLUSION.md) includes four paired conditions, failures, confidence versus coverage and design-level intervals. Every attempt counts. Success requires all detected positions within 2 mm in XY under one-to-one matching and correct through and shoulder flags. This tests opening recognition. It cannot establish dimensional accuracy or full solid topology.

Each repeat policy spends 75 images. The learned threshold sets that budget on initial observations. The other policies rank the batch with the same budget. The first two repeat columns assume the outage clears and registration holds. The final column combines persistent outages and motion. These comparisons deliberately use unscreened replacements. Rows e and f pool two fits on identical designs.

| Rung | Initial | Learned requests | Upper first | Upper first with both disruptions |
|---|---:|---:|---:|---:|
| a · Training mode | 5/192 | 5/192 | 5/192 | 4/192 |
| b · Radius and rear mask | 77/192 | 104/192 | 111/192 | 72/192 |
| c · Region retrieval | 121/192 | 151/192 | 160/192 | 111/192 |
| d · Depth rule | 117/192 | 150/192 | 157/192 | 107/192 |
| e · Raw network on detected regions | 244/384 | 304/384 | 322/384 | 224/384 |
| f · After solver with learned tie-break | 236/384 | 304/384 | 316/384 | 216/384 |

**Raw network.** With clear repeats, each fit gained nine successes using upper first over learned requests. The paired 95% interval for the gain was +0.52 to +9.38 percentage points. Both fits beat b and d. Their one-design advantage over c had an interval including zero. With both disruptions, even the better rule lost ten initially correct designs per fit. The new [batch command](formacad/cli/plan_views.py) exposes the rule without weights. The learned single-capture command remains available.

## Evidence required for editing

**With supplied measurements.** The [registration check](REGISTRATION.md) retained 128/128 aligned repeats. It blocked all 128 half-millimetre camera translations and all 128 two-degree rotations, including separate trials with motion shared across captures. It still accepted 72/128 instances of part slip and every biased survey matching common motion. Noisy markers reduced aligned acceptance to 4/128. The replacement check now requests surveyed readings when image checks alone pass.

**With supplied measurements.** On the reused 192-design panel, the [optional independent dimension check](VERIFIED_EDIT.md) retained 184 nominal previews. With truthful simulated bounds it blocked every tested 0.11 mm and 0.50 mm stale pilot at a 0.10 mm source tolerance. False readings matching a stale source still allowed 167/192 half-millimetre discrepancies. Check provenance and fixture stability.

**STEP round-trip.** The [combined diagnostic](VERIFIED_EDIT.md) uses a supplied program, an exact target, simulated measurements and scripted confirmation. On the reused irregular panel, 122/192 planned drafts reopened with clear aligned repeats. Thirty-five replacements and 35 other previews were refused. With motion, persistent gaps or both, all 75 replacements were refused and only 82/192 drafts reopened per condition. All refusals count. These checks establish persistence of reviewed geometry only.

## Language and real geometry

**Raw network.** The [controlled language replay](INTENT_CONTRASTS.md) isolates two representation failures. With vocabulary 34 and 33.33% of tokens unknown, two opposite verbs map to the same input. With vocabulary 34 and 0% unknown, identical confirmations lose the pending instruction. For either balanced pair, even a perfect classifier with those inputs could identify at most half of the intended actions. On explicit requests (vocabulary 34, 0% unknown), all 384 intent labels were correct yet 29 of 221 guarded proposals were wrong. A 0.99 intent confidence threshold retained all those errors. These scripted contrasts cannot measure independent human language generalization.

**Raw network.** Replaying the historical feedback head on all 200 standing creator groups reproduced the earlier summary byte for byte. Mean section IoU was 0.75278 against 0.76838 for raw input. The paired creator-bootstrap 95% interval for the difference was −0.02225 to −0.00977. Exact component and void counts at both ends improved by 1.625 percentage points with an interval spanning zero. A fresh replay of the [separate residual heads](BALANCE.md) on all 24 additional creator groups also reproduced its summary exactly. Uniform correction reduced mean overlap from 0.82632 to 0.82200 there, with a paired interval spanning zero. Both creator panels have now been reused. Keep raw input available. This replay uses simulated observations of deposited meshes.

## Verification and next decision

A fresh CPU environment built from the lock regenerated 2,432 earlier designs. All three release manifests, five checkpoints, three prediction files and three summaries matched the retained originals byte for byte. Generation and fitting used the preceding tracked snapshot plus the new rebuild command. The final package consolidates result verification across four studies. A second clean export of the final source verified all 14 artifacts, replayed all three earlier studies and reproduced the new occlusion evidence using the rebuilt weights. The original language probe also reproduced its previous aggregate exactly.

All 1,529 CPU tests passed with zero skips in the final clean export. Ruff passed. An earlier run in the changing checkout could not reconcile discovery after tests were added. The clean run supersedes it.

This is a same-host replication with shared native libraries and a trusted local package cache. Hosted CI and independent machine replay remain unverified. Private artifacts stayed outside the tracked tree.

Prioritize a physical pilot with independent part tracking, calibrated readings, reviewed native programs and operator intent. Freeze author and design groups before evaluating contextual requests. Require a measured advantage over retrieval and fixed acquisition rules before scaling. The new evidence still does not support unattended editing.
