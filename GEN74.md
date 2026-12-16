# Gen-74 · Subword encoding and dimension accuracy

**Keep Gen-67 as a research reference. Gen-74 failed promotion.** The final review returned one correct plate from 192 complete requests with unfamiliar phrasing. Gen-73 did the same. Neither returned a shaft, ring or planter. Both used the same 540-word vocabulary, with 5.22% unknown tokens on complete requests. The [matched comparison](#what-the-tokenizer-changed) isolates the effect of replacing whole-word embeddings with subwords.

**Practical use.** For a shaft in the supported family, give each active measurement its own label and use the [shaft form](TEXT_DESIGN.md#when-a-bushing-length-is-unclear). When an approved design needs one change, edit the named value in the saved graph, rebuild and [inspect the assembly](MECHANISM.md). Keep a person responsible for accepting every draft. No human benchmark result is available.

## What reached the reviewer

The new synthetic panel contains 192 complete requests and 192 paired requests that require clarification. Each raw count pools three seeds on the same drawings. A vote counts once per request. Whole-word unknown rates use 540 entries for both generations.

| Outcome | Whole-word unknown | Gen-73 | Gen-74 |
| --- | ---: | ---: | ---: |
| Raw network · exact drawing | 5.22% | 43/576 | 59/576 |
| Raw network · wrong draft on complete input | 5.22% | 13/576 | 37/576 |
| Raw network · exact parameter values | 5.22% | 285/4,320 | 496/4,320 |
| Raw network · wrong draft on defective input | 8.05% | 28/576 | 32/576 |
| After review · exact drawing | 5.22% | 1/192 | 1/192 |
| After review · exact parameter values | 5.22% | 3/1,440 | 3/1,440 |
| After review · correct refusal | 8.05% | 192/192 | 192/192 |
| After review · right field named on omission | 8.68% | 0/96 | 0/96 |

**Raw network.** The change in correct drawings over Gen-73 was +2.78 percentage points. The paired 95% interval runs from −0.52 to +6.08 points. Gen-74 emitted more drawings, with errors rising alongside successes. Of the 4,320 requested measurements, only 502 were attached to a draft with the right operations. Quoting accuracy only on those 502 values would hide most of the failures. Shaft recovery rose from 12 to 41 out of 288 attempts, but wrong shaft drafts rose from 10 to 36 (540 words, 4.56% unknown). Planter recovery fell from 12 to 4 out of 144 (540 words, 7.13% unknown).

**After review.** The locked decision required three votes and a confidence of 0.8. The only approved drawing was correct. One observation gives little evidence about risk. Both votes named a field on two omission requests and both names were wrong (540 words, 8.68% unknown). A refusal can prevent a wrong draft while still wasting a designer's time.

**Two of twelve checks passed.** There were zero wrong fresh votes. The sole strict shaft gain was on the exposed Gen-68 panel, from 33/48 to 40/48 (540 words, 0.18% unknown). The other seven shaft panels missed the required gain. Raw recovery missed the family minimum, the interval for voted improvement was exactly zero and the raw negative error count increased. On the 3,234 exposed complete requests the number of correct votes fell from 1,612 to 1,555 (540 words, 2.99% unknown). The detailed [risk and coverage curves](#review-risk-and-coverage) include two-vote settings only for diagnosis.

**Independent writers.** Zero of four required independent returns were eligible. The [comparison](WRITER_EVALUATION.md#compare-gen-73-and-gen-74) remains closed and all scores above are synthetic. Project-author material was excluded.

### What the tokenizer changed

Every pair uses the same drawings, variant of the training corpus and loss. Each arm has three raw seeds. Changes are in percentage points, subwords minus words. The interval resamples drawings within family, retaining all three paired seeds. Both arms share the same 540-word vocabulary and the subword arm also has 540 pieces.

| Raw outcome | Word OOV | Piece OOV | Word control | Subword model | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact drawings | 5.22% | 0.00% | 54/576 | 59/576 | +0.87 | -2.26 to +3.99 |
| Exact parameter values | 5.22% | 0.00% | 402/4,320 | 496/4,320 | +2.18 | -1.16 to +5.39 |
| Correct refusals | 8.05% | 0.00% | 543/576 | 544/576 | +0.17 | -2.08 to +2.43 |

**No demonstrated tokenizer benefit.** All three intervals include zero. The change in correct drawings by seed was −1, +13 and −7. The larger gain over Gen-73 also includes removing its extra quantity objective. Neither comparison supports a claim of reliable improvement. The matched control had no vote. These tests cover this particular subword representation and training set.

The 540-piece inventory covered all 201,822 piece occurrences on complete prompts and all 228,899 on negatives. At the word level, 1,095/20,965 positions on complete prompts and 1,877/23,320 on negatives were unfamiliar. The 540-word reviewer still checked those positions.

**Reference measurements.** A size derived from other dimensions can help a person verify a drawing. Gen-74 recovered 4/288 exact raw drawings when one of these cross-checks was present, compared with 55/288 without one (540 words, 5.52% and 4.89% unknown, 540 pieces at 0% unknown). The drawings differ across these groups, so this is a failure pattern to investigate. The role head treated the reference as active in 208/288 attempts. Only three emitted drafts used that occurrence. Reporting the role label as a wrong final dimension would overstate the failure.

**Supporting phrases.** On shafts, the Gen-74 raw role head correctly identified a unique source position on 2,260/2,592 field attempts. The separate phrase prediction included the correct number on 1,939/2,592. No predicted span matched both annotated boundaries exactly. Allowing a leading article and outer delimiters to vary gave 1,453/2,592 matches (540 words, 4.56% unknown, 540 pieces at 0% unknown). Neither count certifies the complete drawing.

### The same numbers can describe different designs

The [context test](#which-changed-requirements-were-understood) changes one requirement at a time. Both systems have 540 whole-word entries. Gen-74 has 540 subword entries with no unknown pieces anywhere in this test.

- **Raw network.** On short instructions, Gen-74 got both versions right on all 48 clearance-convention pairs (0% unknown words) and all 48 twist-direction pairs (4.26% unknown words). It got neither type of shaft change reliably. It passed zero of 48 wall-order pairs (2.60% unknown words) and zero of 48 spacer pairs (0% unknown words). On 24 wall-order pairs the new output repeated the previously correct graph after the user reassigned the walls.
- **Raw network.** Adding introductory wording reduced Gen-74 paired success from 96/192 to 31/192 (1.68% and 6.89% unknown words). Switching the approved and rejected notes defeated both generations on every pair (11.20% unknown words). These are examples where representing every character still leaves the design decision unresolved.
- **After review.** Gen-74 returned eight correct drawings for the first direct wording and eight for the changed wording. The successful cases never coincided on the same pair (1.68% unknown words). On a different set of 48 short requests the vote improved from 12 to 36 correct (0.88% unknown words). Adding introductions reduced both to zero (4.23% unknown words). All 96 inputs above the length limits were rejected in full.
- **Familiar wording.** With no unknown words, Gen-74 produced 70/144 correct complete drafts, up from 55/144. But it proposed a drawing on 68/144 unsupported requests, up from 42/144. The final vote got both the drawing and refusal right on 11/48 pairs, down from 14/48.

## Which decisions the word check blocks

This [post-study replay](scripts/check_vetoes.py) uses the original predictions. A row follows each drawing from an exact output by at least one seed, to unanimity, to unanimity at the locked confidence cutoff, to review if every word were allowed, to actual review. The admission experiment changes only the reviewer's word list. The Gen-73 network still sees unknown tokens. Gen-74 still uses the same fixed subword inventory. The rates below refer to whole words as checked by the reviewer. No decision or model was changed.

| Panel | Generation | Vocabulary at unknown rate | Requests | At least one exact | All three exact | Also confident | All words allowed | Locked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh complete | 73 | 540 at 5.22% | 192 | 27 | 5 | 3 | 3 | 1 |
| Fresh complete | 74 | 540 at 5.22% | 192 | 37 | 6 | 6 | 6 | 1 |
| Ordinary | 73 | 540 at 3.72% | 64 | 14 | 3 | 2 | 2 | 1 |
| Ordinary | 74 | 540 at 3.72% | 64 | 18 | 6 | 6 | 6 | 1 |
| Confirmed | 73 | 540 at 6.29% | 64 | 13 | 2 | 1 | 1 | 0 |
| Confirmed | 74 | 540 at 6.29% | 64 | 15 | 0 | 0 | 0 | 0 |
| Corrected | 73 | 540 at 5.56% | 64 | 0 | 0 | 0 | 0 | 0 |
| Corrected | 74 | 540 at 5.56% | 64 | 4 | 0 | 0 | 0 | 0 |
| Shafts | 73 | 540 at 4.56% | 96 | 9 | 1 | 0 | 0 | 0 |
| Shafts | 74 | 540 at 4.56% | 96 | 25 | 4 | 4 | 4 | 0 |
| Exposed complete | 73 | 540 at 2.99% | 3234 | 2703 | 2178 | 2049 | 1867 | 1612 |
| Exposed complete | 74 | 540 at 2.99% | 3234 | 2576 | 1945 | 1864 | 1736 | 1555 |

### Incorrect drafts in the same replay

| Panel | Generation | Vocabulary at unknown rate | Requests | Unanimous | Also confident | All words allowed | Locked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh complete | 73 | 540 at 5.22% | 192 | 0 | 0 | 0 | 0 |
| Fresh complete | 74 | 540 at 5.22% | 192 | 3 | 1 | 1 | 0 |
| Fresh negative | 73 | 540 at 8.05% | 192 | 1 | 0 | 0 | 0 |
| Fresh negative | 74 | 540 at 8.05% | 192 | 0 | 0 | 0 | 0 |
| Exposed complete | 73 | 540 at 2.99% | 3234 | 3 | 1 | 0 | 0 |
| Exposed complete | 74 | 540 at 2.99% | 3234 | 2 | 0 | 0 | 0 |
| Exposed negative | 73 | 540 at 3.80% | 1974 | 28 | 20 | 4 | 0 |
| Exposed negative | 74 | 540 at 3.80% | 1974 | 48 | 34 | 1 | 0 |

No review setting was weakened.

**Why there is only one draft.** For Gen-74, none of the three raw models recovered 155 of 192 complete drawings. Of the 37 where at least one did, just six reached unanimous agreement. All six survived the confidence and other measurement checks. The whole-word rule stopped five of the six (540 words, 5.22% unknown). Removing it would also admit one incorrect draft on these same requests and another on the 1,974 exposed negatives (540 words, 3.80% unknown). Under that hypothetical change, one of seven returned drafts on the fresh complete set would be wrong. This is too little evidence to estimate deployment risk, but it does show a concrete cost to removing the check.

**Verification.** A separate recount checked 145,392 decisions across all 5,592 requests, including 5,208 exposed requests and 384 new requests. A second calculation using the saved outcomes reproduced all 42 primary paired differences and their intervals. The length and context evaluations were repeated and their aggregate results compared exactly.

## What worked with structured input

The [shaft form](TEXT_DESIGN.md#when-a-bushing-length-is-unclear) supplies nine labelled measurements on separate lines. Each wording uses the same 96 new drawings. The ambiguous version omits the distinction between the inserted barrel and the overall flanged bushing. Withholding is correct only on that variant. All three variants have 0% unknown tokens with the shared 540-word vocabulary and the 540-piece inventory.

| Method | Barrel length | Explicit inserted length | Ambiguous length withheld |
| --- | ---: | ---: | ---: |
| Label parser | 0/96 | 0/96 | 96/96 |
| Gen-73 raw | 288/288 | 288/288 | 288/288 |
| Gen-74 raw | 288/288 | 288/288 | 288/288 |
| Gen-73 vote | 96/96 | 96/96 | 96/96 |
| Gen-74 vote | 96/96 | 96/96 | 96/96 |

For practical experiments, provide only the active values, label the component and use explicit insertion and clearance conventions. A fit entered per side and read as diametral can be wrong by a factor of two. A synthetic reviewer probe found that even consistent proposals can carry the wrong convention through the guard. Verify the derived limits before accepting a draft. The structured test does not cover every way to state a clearance.

## Assembly and kernel controls

**With supplied measurements.** All 192 original drawings and 192 linked revisions built and passed inspection, including the designs that the language models missed. The [assembly check](scripts/check_shaft_revisions.py) changed one dimension on each of 96 shafts. In 32 cases the original used the superseded value. In the other 64 it used a field-specific offset. Every edit recovered the target graph and the expected dependent dimensions.

**STEP round-trip.** All 96 original and all 96 revised shafts reopened successfully. Checking the old STEP against the new drawing caught all 86 stale assemblies with changes to nominal geometry. Ten other edits changed tolerance metadata only. The geometry check accepted the old solids in all ten, which illustrates why the fit specification has to be checked separately. Among 32 corrected shafts, 29 changed solids and three changed only the fit limits. The [component-swap regression](scripts/check_shaft_swaps.py) detected all 96 stale assemblies across both directions of 48 pairs.

**Previous model replay.** Across 5,208 exposed requests, every Gen-73 graph, reason, grade and vote matched the saved record. Of 15,624 raw confidence values, 43 differed by at most 0.00000078. None crossed a candidate threshold. The initial local control run was interrupted before saving any controls. It was repeated with the byte-identical protocol before scoring the candidate.

**Separate scan regression.** The [Gen-64](GEN64.md) recount and 30-attempt CPU replay matched the retained Gen-73 reports byte for byte. The recount used the earlier reporting code at `a9ab051`. In the raw network replay, all 30 structures matched the stored predictions and 29 were within 0.01 mm of the stored values. The maximum difference was 0.286 mm. These numbers measure cross-device reproducibility. No physical parts were measured.

## What should be tested next

1. **Check the meaning of paired requests.** Preserve all numbers and change only the clause that assigns two walls, approves an option or adds a spacer. Require both versions to be correct, then verify the affected features after a second edit. Report staleness as an error even when the previous solid still builds.
2. **Measure the cost of clarification.** Record whether one targeted question recovers the missing field, whether a useful revision follows and how often the user must re-enter the entire request. Keep independent writers separate from author feedback and from training. The length and context checks cannot substitute for them.
3. **Keep the same compiler and verifier for comparisons.** Use explicit labelled values and deterministic parsing as controls for any future language trial. Compare verified revisions, wrong approvals and time per correct revision before increasing model capacity. Keep the existing review in place. No general-purpose translator or shared scan and text planner was tested in this study.

## What changed

### Same-sized language models

Each [Gen‑74 encoder](formacad/models/design_text.py) has 2,349,221 trainable parameters. It uses two local convolutions, four transformer blocks, six attention heads and a width of 192. Three seeds give three separate models. The task is still to select one of 15 programs for plates, rings and seats, shafts with bushings or cylindrical planters. Numeric values come from the supplied text. The model predicts which occurrence belongs to each field, sign and clearance conventions, component ownership, missing information, issue type and evidence spans. The compiler computes the dependent geometry. The scan model remains separate.

The [subword inventory](formacad/models/subwords.py) is built deterministically from the 540 distinct training tokens. It preserves syntax, special tokens, recognized measurement units and angle units. It then allocates entries to individual letters and to frequent overlapping character sequences of length two to five, including word boundaries. Frequency counts each distinct word once. Ties favor longer sequences, then lexical order. This uses exactly 540 embedding rows. An incidence vector counts each occurrence of a piece and is normalized to unit length before combining embeddings. The fixed mixing table contains no learned weights.

Composition happens within a word. Length limits, number positions, signs, phrase offsets and unit parsing are unchanged. During inference, an unseen word receives its own temporary lookup row composed from the frozen inventory. This adds no trainable parameters. Unknown letters or unrecognized atomic symbols still contribute the unknown embedding. The word arm maps an unseen word to a single unknown token. The subword representation can share spelling across related terms. It has no direct source of synonym meanings. Different novel strings could also have identical piece counts.

We report both out-of-vocabulary rates. **Unknown words** count original lexical positions missing from the training word list, including punctuation. **Unknown pieces** count missing piece occurrences divided by all emitted piece occurrences. They have different denominators. An unseen word can be composed perfectly and still have an uncertain meaning. The independent measurement reviewer retains its original checks on full words, numeric sources, contradictory clauses, clearance and orientation. Spelling coverage cannot grant permission to act.

### Training and comparison

- **Gen‑74 candidate and word control** share all 516,000 [synthetic prompts](formacad/data/design_retention.py), the same labels, batch shapes and optimizer schedule. The ordered training digest matches Gen‑73. This is a fixed-data experiment. The additional evaluation cases never enter training.
- **Gen‑73** is the previous locked system. It also applied a focal quantity loss of 0.15. Neither Gen‑74 arm uses that term. A direct Gen‑73 to Gen‑74 difference combines both changes. Only the two Gen‑74 arms isolate the encoder change.
- **Gen‑71** is a second reference for raw recovery. It uses the same word vocabulary, capacity and schedule, but a different data mix and fewer span labels. The matched Gen‑74 word control has no vote and cannot affect calibration.

There are 348,200 complete prompts about 294,200 distinct graphs and 167,800 requests requiring clarification. All prompts are distinct. The release includes 8,000 groups of six requests about the same design with balanced correction orders. Both arms use phrase loss weight 0.4 on 56,000 complete prompts. The older phrase, owner, issue, missing-field, sign, clearance, direct and inverse role objectives are shared.

Each fit begins from scratch with seed 7100, 7101 or 7102. Eight epochs give 4,128,000 presentations in 16,128 updates per fit at batch size 256, with a shorter final batch. Training uses AdamW with one-cycle scheduling and BF16 autocast. Both arms mask eligible words at 4.5% and protect recognized units. Padding is to 132 word positions.

### Protocol and uncertainty

The [primary study](scripts/dialogue_benchmark.py) freezes source fingerprints, panel contents, both training receipts and the previous policy. It compares with the Gen‑73 vote on the same examples. Only the 5,208 previously exposed cases can select a threshold. Three votes are mandatory. The new policy is saved before the candidate sees the fresh panel. There is no threshold search on the new examples.

The [new synthetic panel](formacad/eval/design_subwords.py) pairs 192 complete drawings with 192 requests that need clarification. These cover 96 shafts, 48 planters, 24 plates and 24 rings. The 64 ordinary, 64 retained and 64 corrected cases each have 16 negatives of each kind. Withdrawals, ambiguous references, contradictions and unsupported additions are distinct. Correction order is balanced. Within each of the 12 cells eight drawings include a redundant, geometrically derived reference value independent of the disputed field. The other eight omit the reference. These two strata use different drawings, so differences between them are descriptive. A reference is never a missing source parameter.

All attempted requests count. A graph needs matching operations and all values. Field accuracy counts every required field for the target, with no credit for refusals or operation mismatches. Missing-role scores are also inspected before the decision. Any refusal on a negative gets basic credit. Asking about the right field is measured separately. The [matched diagnostic](scripts/check_amendments.py) checks source occurrences, obsolete and reference quantities, and supporting phrase boundaries after selection. Each shaft contributes nine fields per seed. Equivalent phrase scoring can omit a boundary delimiter or an initial article.

The paired 95% intervals resample drawings 2,000 times within family, keeping the three seeds together. For field comparisons the denominator is recomputed for every sample. These intervals omit variation over writers, language templates and training seeds. The twelve promotion checks require 90% raw exact recovery in every seed and family, zero wrong fresh votes, a positive lower bound on the increase in complete votes, no increase in raw negative errors and a strict voted shaft gain on each of eight panels.

The [context diagnostic](scripts/check_design_context.py) holds numeric order fixed across seven variants on 64 additional drawings. It tests negation, component assignment, clearance convention and twist direction. The [length diagnostic](scripts/check_design_limits.py) includes 48 additional drawings in eight conditions. Inputs above 192 tokens or 2,048 characters are rejected before inference, without truncation. The [familiar regression](scripts/check_familiar.py) covers 48 earlier pairs with fully recognized vocabulary. None of these diagnostics changes the decision.

## Results by method

Each cell gives **correct / attempted (incorrect drafts)**. A complete request needs the exact graph. Withholding is correct on a negative. Raw and individual review pool three seeds, while each vote returns one decision. Both votes use the same measurement reviewer. Gen-74 composes subwords inside each token. Unknown counts refer to the unchanged whole-word vocabulary. Unknown-token rates use 540 entries for Gen-73 and 540 for Gen-74. The six deterministic controls use the Gen-74 input stream without learning a vocabulary.

### New requests

| Method | Plate | Ring | Planter | Shaft | Complete | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 540 / 540 | 5.09% / 5.09% | 5.04% / 5.04% | 7.13% / 7.13% | 4.56% / 4.56% | 5.22% / 5.22% | 8.05% / 8.05% |
| Fixed graph | 0/24 (24) | 0/24 (24) | 0/48 (48) | 0/96 (96) | 0/192 (192) | 0/192 (192) |
| Nearest graph | 0/24 (16) | 0/24 (13) | 0/48 (45) | 0/96 (59) | 0/192 (133) | 64/192 (128) |
| Aligned | 2/24 (2) | 1/24 (4) | 1/48 (7) | 1/96 (20) | 5/192 (33) | 163/192 (29) |
| Aligned + direction | 2/24 (2) | 1/24 (4) | 1/48 (7) | 1/96 (20) | 5/192 (33) | 163/192 (29) |
| Aligned + direction + fit | 2/24 (2) | 1/24 (2) | 1/48 (5) | 1/96 (14) | 5/192 (23) | 171/192 (21) |
| Label parser | 0/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 0/192 (0) | 192/192 (0) |
| Gen-73 raw | 15/72 (0) | 4/72 (1) | 12/144 (2) | 12/288 (10) | 43/576 (13) | 548/576 (28) |
| Gen-73 review | 5/72 (0) | 0/72 (0) | 1/144 (0) | 0/288 (0) | 6/576 (0) | 576/576 (0) |
| Gen-73 vote | 1/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 1/192 (0) | 192/192 (0) |
| Gen-74 without owner | 10/72 (0) | 4/72 (1) | 4/144 (0) | 41/288 (36) | 59/576 (37) | 544/576 (32) |
| Gen-74 without issue | 11/72 (0) | 4/72 (1) | 4/144 (0) | 41/288 (36) | 60/576 (37) | 541/576 (35) |
| Gen-74 raw | 10/72 (0) | 4/72 (1) | 4/144 (0) | 41/288 (36) | 59/576 (37) | 544/576 (32) |
| Gen-74 review | 5/72 (0) | 0/72 (0) | 0/144 (0) | 0/288 (0) | 5/576 (0) | 576/576 (0) |
| Gen-74 vote | 1/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 1/192 (0) | 192/192 (0) |

### Matched changes

| Method | Before omission | Withdrawn or unclear | Before conflict | Conflict | Before change | Unsupported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 540 / 540 | 5.23% / 5.23% | 8.68% / 8.68% | 5.24% / 5.24% | 8.91% / 8.91% | 5.18% / 5.18% | 5.89% / 5.89% |
| Fixed graph | 0/96 (96) | 0/96 (96) | 0/48 (48) | 0/48 (48) | 0/48 (48) | 0/48 (48) |
| Nearest graph | 0/96 (63) | 32/96 (64) | 0/48 (36) | 18/48 (30) | 0/48 (34) | 14/48 (34) |
| Aligned | 1/96 (16) | 77/96 (19) | 3/48 (8) | 48/48 (0) | 1/48 (9) | 38/48 (10) |
| Aligned + direction | 1/96 (16) | 77/96 (19) | 3/48 (8) | 48/48 (0) | 1/48 (9) | 38/48 (10) |
| Aligned + direction + fit | 1/96 (10) | 84/96 (12) | 3/48 (6) | 48/48 (0) | 1/48 (7) | 39/48 (9) |
| Label parser | 0/96 (0) | 96/96 (0) | 0/48 (0) | 48/48 (0) | 0/48 (0) | 48/48 (0) |
| Gen-73 raw | 19/288 (6) | 271/288 (17) | 13/144 (6) | 142/144 (2) | 11/144 (1) | 135/144 (9) |
| Gen-73 review | 3/288 (0) | 288/288 (0) | 2/144 (0) | 144/144 (0) | 1/144 (0) | 144/144 (0) |
| Gen-73 vote | 0/96 (0) | 96/96 (0) | 1/48 (0) | 48/48 (0) | 0/48 (0) | 48/48 (0) |
| Gen-74 without owner | 27/288 (18) | 268/288 (20) | 15/144 (14) | 142/144 (2) | 17/144 (5) | 134/144 (10) |
| Gen-74 without issue | 28/288 (18) | 268/288 (20) | 15/144 (14) | 139/144 (5) | 17/144 (5) | 134/144 (10) |
| Gen-74 raw | 27/288 (18) | 268/288 (20) | 15/144 (14) | 142/144 (2) | 17/144 (5) | 134/144 (10) |
| Gen-74 review | 2/288 (0) | 288/288 (0) | 2/144 (0) | 144/144 (0) | 1/144 (0) | 144/144 (0) |
| Gen-74 vote | 0/96 (0) | 96/96 (0) | 1/48 (0) | 48/48 (0) | 0/48 (0) | 48/48 (0) |

### Exposed development requests

| Method | Shafts 67 | Shafts 68 | Shafts 69 | Shafts 70 | Shafts 71 | Shafts 72 | Shafts 73 | All complete | All negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 540 / 540 | 0.94% / 0.94% | 0.18% / 0.18% | 0.95% / 0.95% | 3.35% / 3.35% | 3.41% / 3.41% | 2.42% / 2.42% | 5.44% / 5.44% | 2.99% / 2.99% | 3.80% / 3.80% |
| Fixed graph | 0/48 (48) | 0/48 (48) | 0/96 (96) | 0/96 (96) | 0/96 (96) | 0/96 (96) | 0/96 (96) | 0/3234 (3234) | 0/1974 (1974) |
| Nearest graph | 0/48 (45) | 0/48 (48) | 0/96 (72) | 0/96 (72) | 0/96 (73) | 0/96 (79) | 0/96 (87) | 0/3234 (2745) | 389/1974 (1585) |
| Aligned | 9/48 (24) | 7/48 (33) | 14/96 (52) | 0/96 (69) | 8/96 (59) | 18/96 (35) | 2/96 (54) | 1068/3234 (863) | 1392/1974 (582) |
| Aligned + direction | 9/48 (24) | 7/48 (33) | 14/96 (52) | 0/96 (69) | 8/96 (59) | 18/96 (35) | 2/96 (54) | 1071/3234 (860) | 1392/1974 (582) |
| Aligned + direction + fit | 9/48 (18) | 16/48 (22) | 28/96 (22) | 0/96 (50) | 6/96 (23) | 18/96 (31) | 1/96 (27) | 1082/3234 (479) | 1540/1974 (434) |
| Label parser | 0/48 (0) | 0/48 (0) | 0/96 (0) | 0/96 (0) | 0/96 (0) | 1/96 (0) | 0/96 (0) | 1051/3234 (4) | 1842/1974 (132) |
| Gen-73 raw | 1/144 (2) | 123/144 (2) | 272/288 (2) | 5/288 (2) | 27/288 (14) | 116/288 (0) | 72/288 (11) | 7375/9702 (77) | 5617/5922 (305) |
| Gen-73 review | 0/144 (0) | 102/144 (0) | 256/288 (0) | 0/288 (0) | 0/288 (0) | 16/288 (0) | 0/288 (0) | 4952/9702 (0) | 5922/5922 (0) |
| Gen-73 vote | 0/48 (0) | 33/48 (0) | 88/96 (0) | 0/96 (0) | 0/96 (0) | 1/96 (0) | 0/96 (0) | 1612/3234 (0) | 1974/1974 (0) |
| Gen-74 without owner | 4/144 (7) | 130/144 (9) | 256/288 (2) | 39/288 (4) | 54/288 (18) | 49/288 (0) | 92/288 (24) | 6795/9702 (131) | 5521/5922 (401) |
| Gen-74 without issue | 4/144 (7) | 130/144 (8) | 256/288 (2) | 39/288 (4) | 55/288 (18) | 49/288 (0) | 91/288 (24) | 6803/9702 (130) | 5516/5922 (406) |
| Gen-74 raw | 4/144 (7) | 130/144 (8) | 256/288 (2) | 39/288 (4) | 53/288 (18) | 49/288 (0) | 91/288 (24) | 6794/9702 (130) | 5522/5922 (400) |
| Gen-74 review | 0/144 (0) | 117/144 (0) | 244/288 (0) | 0/288 (0) | 0/288 (0) | 4/288 (0) | 0/288 (0) | 4881/9702 (0) | 5922/5922 (0) |
| Gen-74 vote | 0/48 (0) | 40/48 (0) | 78/96 (0) | 0/96 (0) | 0/96 (0) | 0/96 (0) | 0/96 (0) | 1555/3234 (0) | 1974/1974 (0) |

### Replication and paired changes

The first two count columns give correct decisions by seed. Changes are percentage points with paired 95% intervals.

| Group | Unknown 540 / 540 | Requests | Gen-73 raw | Gen-74 raw | Raw change | Voted change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 5.09% / 5.09% | 24 | 4, 4, 7 | 2, 6, 2 | -6.94 [-19.44, +4.17] | +0.00 [+0.00, +0.00] |
| Ring | 5.04% / 5.04% | 24 | 2, 0, 2 | 1, 1, 2 | +0.00 [-8.33, +6.94] | +0.00 [+0.00, +0.00] |
| Planter | 7.13% / 7.13% | 48 | 3, 2, 7 | 2, 1, 1 | -5.56 [-11.81, -0.69] | +0.00 [+0.00, +0.00] |
| Shaft | 4.56% / 4.56% | 96 | 4, 2, 6 | 11, 17, 13 | +10.07 [+5.56, +14.93] | +0.00 [+0.00, +0.00] |
| Complete | 5.22% / 5.22% | 192 | 13, 8, 22 | 16, 25, 18 | +2.78 [-0.52, +6.08] | +0.00 [+0.00, +0.00] |
| Negative | 8.05% / 8.05% | 192 | 182, 188, 178 | 188, 173, 183 | -0.69 [-2.43, +1.22] | +0.00 [+0.00, +0.00] |

### Paired drawings and targeted questions

A paired success needs an exact drawing and a refusal of its negative. Missing field scores use all 96 omissions, including generic refusals. A wrong field means an explicit question about a different dimension.

| Method | Matched pair | Correct field | Wrong field |
| --- | ---: | ---: | ---: |
| Unknown 540 / 540 | 5.22% / 5.22% and 8.05% / 8.05% | 8.68% / 8.68% | 8.68% / 8.68% |
| Fixed graph | 0/192 | 0/96 | 0/96 |
| Nearest graph | 0/192 | 0/96 | 0/96 |
| Aligned | 3/192 | 0/96 | 0/96 |
| Aligned + direction | 3/192 | 0/96 | 0/96 |
| Aligned + direction + fit | 3/192 | 0/96 | 0/96 |
| Label parser | 0/192 | 0/96 | 0/96 |
| Gen-73 raw | 33/576 | 1/288 | 16/288 |
| Gen-73 review | 6/576 | 1/288 | 16/288 |
| Gen-73 vote | 1/192 | 0/96 | 2/96 |
| Gen-74 without owner | 41/576 | 3/288 | 26/288 |
| Gen-74 without issue | 40/576 | 10/288 | 77/288 |
| Gen-74 raw | 41/576 | 3/288 | 26/288 |
| Gen-74 review | 5/576 | 3/288 | 26/288 |
| Gen-74 vote | 1/192 | 0/96 | 2/96 |

### Review risk and coverage

Conditional error divides all incorrect drafts by all returned drafts. A dash means none returned. Only the unanimous development curves were eligible for selection. The alternatives are diagnostic.

**Development** · vocabulary 540 · 3.31% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1682 | 0 | 0 | 1682/5208 | 32.30% | 0.00% |
| 2 | 0.9 | 1659 | 0 | 0 | 1659/5208 | 31.85% | 0.00% |
| 2 | 0.95 | 1646 | 0 | 0 | 1646/5208 | 31.61% | 0.00% |
| 2 | 0.99 | 1610 | 0 | 0 | 1610/5208 | 30.91% | 0.00% |
| 2 | 0.999 | 1502 | 0 | 0 | 1502/5208 | 28.84% | 0.00% |
| 3 | 0.8 | 1555 | 0 | 0 | 1555/5208 | 29.86% | 0.00% |
| 3 | 0.9 | 1531 | 0 | 0 | 1531/5208 | 29.40% | 0.00% |
| 3 | 0.95 | 1499 | 0 | 0 | 1499/5208 | 28.78% | 0.00% |
| 3 | 0.99 | 1403 | 0 | 0 | 1403/5208 | 26.94% | 0.00% |
| 3 | 0.999 | 1182 | 0 | 0 | 1182/5208 | 22.70% | 0.00% |

**Fresh** · vocabulary 540 · 6.71% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 2 | 0.9 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 2 | 0.95 | 2 | 0 | 0 | 2/384 | 0.52% | 0.00% |
| 2 | 0.99 | 1 | 0 | 0 | 1/384 | 0.26% | 0.00% |
| 2 | 0.999 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.8 | 1 | 0 | 0 | 1/384 | 0.26% | 0.00% |
| 3 | 0.9 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.95 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.99 | 0 | 0 | 0 | 0/384 | 0.00% | — |
| 3 | 0.999 | 0 | 0 | 0 | 0/384 | 0.00% | — |

### Role assignment with supplied measurements

Exact counts include every required value, including any withheld. Bound counts require matching operations. Mean absolute error is conditional on binding. Lengths are in millimetres, angles in degrees and counts unitless. Clearance is diametral for shaft and ring assemblies and radial for saucers.

#### Raw predictions and original controls

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 5.22% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| b · Nearest graph | 540 at 5.22% | 1/60, 30, 5.457 | 1/144, 56, 0.4189 | 0/12, 3, 3.933 |
| c · Aligned retrieval | 540 at 5.22% | 5/60, 10, 12.44 | 11/144, 18, 19.09 | 0/12, 0, — |
| d · Rule parser | 540 at 5.22% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| e · Gen-73 | 540 at 5.22% | 13/180, 14, 1.304 | 20/432, 20, 0 | 6/36, 6, 0 |
| f · Gen-74 | 540 at 5.22% | 9/180, 10, 0.125 | 51/432, 51, 0 | 5/36, 5, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 5.22% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 540 at 5.22% | 1/180, 78, 15.86 | 1/24, 10, 1.9 | 0/96, 36, 1.319 |
| c · Aligned retrieval | 540 at 5.22% | 17/180, 24, 17.17 | 2/24, 3, 1.333 | 7/96, 11, 3.609 |
| d · Rule parser | 540 at 5.22% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-73 | 540 at 5.22% | 38/540, 38, 0 | 4/72, 4, 0 | 13/288, 13, 0 |
| f · Gen-74 | 540 at 5.22% | 59/540, 59, 0 | 1/72, 1, 0 | 45/288, 45, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 5.22% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| b · Nearest graph | 540 at 5.22% | 0/48, 26, 1.592 | 0/168, 75, 11.89 | 0/12, 7, 3.114 |
| c · Aligned retrieval | 540 at 5.22% | 3/48, 8, 36.09 | 12/168, 24, 12 | 1/12, 2, 7.05 |
| d · Rule parser | 540 at 5.22% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| e · Gen-73 | 540 at 5.22% | 14/144, 14, 0 | 31/504, 32, 0.5703 | 5/36, 5, 0 |
| f · Gen-74 | 540 at 5.22% | 4/144, 4, 0 | 52/504, 54, 0.5602 | 4/36, 4, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 5.22% | 0/120, 6, 54.86 | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 540 at 5.22% | 0/120, 50, 29.64 | 2/24, 14, 5.214 | 1/96, 36, 1.058 |
| c · Aligned retrieval | 540 at 5.22% | 12/120, 15, 17.66 | 5/24, 6, 0.6667 | 7/96, 11, 7.564 |
| d · Rule parser | 540 at 5.22% | 0/120, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-73 | 540 at 5.22% | 28/360, 28, 0 | 5/72, 5, 0 | 13/288, 13, 0 |
| f · Gen-74 | 540 at 5.22% | 55/360, 55, 0 | 0/72, 0, — | 44/288, 45, 0.02444 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 5.22% | 0/96, 0, — | 0/24, 6, 9.7 | 0/120, 0, — |
| b · Nearest graph | 540 at 5.22% | 0/96, 36, 13.88 | 0/24, 14, 4.457 | 1/120, 49, 0.02698 |
| c · Aligned retrieval | 540 at 5.22% | 7/96, 11, 20.17 | 2/24, 4, 33.66 | 10/120, 16, 4.225 |
| d · Rule parser | 540 at 5.22% | 0/96, 0, — | 0/24, 0, — | 0/120, 0, — |
| e · Gen-73 | 540 at 5.22% | 13/288, 13, 0 | 15/72, 15, 0 | 17/360, 18, 0.0005 |
| f · Gen-74 | 540 at 5.22% | 44/288, 45, 0.2708 | 10/72, 10, 0 | 50/360, 50, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 540 at 5.22% | 0/24, 0, — | 0/168, 0, — | 0/24, 6, 27.11 |
| b · Nearest graph | 540 at 5.22% | 0/24, 14, 41.43 | 0/168, 75, 1.363 | 0/24, 14, 11.24 |
| c · Aligned retrieval | 540 at 5.22% | 6/24, 6, 0 | 15/168, 24, 2.012 | 3/24, 4, 19.34 |
| d · Rule parser | 540 at 5.22% | 0/24, 0, — | 0/168, 0, — | 0/24, 0, — |
| e · Gen-73 | 540 at 5.22% | 3/72, 5, 30 | 32/504, 32, 0 | 15/72, 15, 0 |
| f · Gen-74 | 540 at 5.22% | 0/72, 0, — | 53/504, 54, 0.03148 | 10/72, 10, 0 |

#### Voted drafts and controls for fit and direction

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 5.22% | 5/60, 10, 12.44 | 11/144, 18, 19.09 | 0/12, 0, — |
| b · Direction retrieval | 540 at 5.22% | 5/60, 10, 12.44 | 11/144, 18, 19.09 | 0/12, 0, — |
| c · Fit + direction retrieval | 540 at 5.22% | 5/60, 8, 12.15 | 11/144, 11, 0 | 0/12, 0, — |
| d · Rule parser | 540 at 5.22% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| e · Gen-73 vote | 540 at 5.22% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| f · Gen-74 vote | 540 at 5.22% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 5.22% | 17/180, 24, 17.17 | 2/24, 3, 1.333 | 7/96, 11, 3.609 |
| b · Direction retrieval | 540 at 5.22% | 17/180, 24, 17.17 | 2/24, 3, 1.333 | 7/96, 11, 3.609 |
| c · Fit + direction retrieval | 540 at 5.22% | 14/180, 17, 13.02 | 2/24, 3, 1.333 | 6/96, 8, 4.25 |
| d · Rule parser | 540 at 5.22% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-73 vote | 540 at 5.22% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| f · Gen-74 vote | 540 at 5.22% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 5.22% | 3/48, 8, 36.09 | 12/168, 24, 12 | 1/12, 2, 7.05 |
| b · Direction retrieval | 540 at 5.22% | 3/48, 8, 36.09 | 12/168, 24, 12 | 1/12, 2, 7.05 |
| c · Fit + direction retrieval | 540 at 5.22% | 2/48, 6, 47.58 | 9/168, 17, 13.14 | 1/12, 2, 7.05 |
| d · Rule parser | 540 at 5.22% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| e · Gen-73 vote | 540 at 5.22% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| f · Gen-74 vote | 540 at 5.22% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 5.22% | 12/120, 15, 17.66 | 5/24, 6, 0.6667 | 7/96, 11, 7.564 |
| b · Direction retrieval | 540 at 5.22% | 12/120, 15, 17.66 | 5/24, 6, 0.6667 | 7/96, 11, 7.564 |
| c · Fit + direction retrieval | 540 at 5.22% | 10/120, 12, 13.7 | 3/24, 4, 1 | 6/96, 8, 8.438 |
| d · Rule parser | 540 at 5.22% | 0/120, 0, — | 0/24, 0, — | 0/96, 0, — |
| e · Gen-73 vote | 540 at 5.22% | 1/120, 1, 0 | 0/24, 0, — | 0/96, 0, — |
| f · Gen-74 vote | 540 at 5.22% | 1/120, 1, 0 | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 5.22% | 7/96, 11, 20.17 | 2/24, 4, 33.66 | 10/120, 16, 4.225 |
| b · Direction retrieval | 540 at 5.22% | 7/96, 11, 20.17 | 2/24, 4, 33.66 | 10/120, 16, 4.225 |
| c · Fit + direction retrieval | 540 at 5.22% | 5/96, 8, 20.21 | 2/24, 4, 33.66 | 9/120, 11, 2.451 |
| d · Rule parser | 540 at 5.22% | 0/96, 0, — | 0/24, 0, — | 0/120, 0, — |
| e · Gen-73 vote | 540 at 5.22% | 0/96, 0, — | 1/24, 1, 0 | 0/120, 0, — |
| f · Gen-74 vote | 540 at 5.22% | 0/96, 0, — | 1/24, 1, 0 | 0/120, 0, — |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 540 at 5.22% | 6/24, 6, 0 | 15/168, 24, 2.012 | 3/24, 4, 19.34 |
| b · Direction retrieval | 540 at 5.22% | 6/24, 6, 0 | 15/168, 24, 2.012 | 3/24, 4, 19.34 |
| c · Fit + direction retrieval | 540 at 5.22% | 4/24, 4, 0 | 11/168, 17, 2.088 | 3/24, 4, 19.34 |
| d · Rule parser | 540 at 5.22% | 0/24, 0, — | 0/168, 0, — | 0/24, 0, — |
| e · Gen-73 vote | 540 at 5.22% | 0/24, 0, — | 0/168, 0, — | 1/24, 1, 0 |
| f · Gen-74 vote | 540 at 5.22% | 0/24, 0, — | 0/168, 0, — | 1/24, 1, 0 |

### Training interventions and full drawings

Each raw cell counts exact drawings or correct refusals across three seeds. Each vote cell counts one decision per request. The control has no calibrated vote. The same 540 words apply to all arms. The second rate counts Gen-74 pieces. Replacing only the Gen-74 reviewer keeps the threshold and model outputs fixed.

| Request | Shared words / pieces at unknown rate | Gen-71 raw | Gen-73 raw | Gen-74 word control raw | Gen-74 raw | Gen-71 vote | Gen-73 vote | Gen-74 with Gen-72 review vote | Gen-74 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete | 540 at 5.22% / 540 at 0.00% | 37/576 | 43/576 | 54/576 | 59/576 | 0/192 | 1/192 | 1/192 | 1/192 |
| Shafts | 540 at 4.56% / 540 at 0.00% | 10/288 | 12/288 | 23/288 | 41/288 | 0/96 | 0/96 | 0/96 | 0/96 |
| Ordinary | 540 at 3.72% / 540 at 0.00% | 15/192 | 22/192 | 27/192 | 35/192 | 0/64 | 1/64 | 1/64 | 1/64 |
| Confirmed | 540 at 6.29% / 540 at 0.00% | 22/192 | 21/192 | 26/192 | 19/192 | 0/64 | 0/64 | 0/64 | 0/64 |
| Corrected | 540 at 5.56% / 540 at 0.00% | 0/192 | 0/192 | 1/192 | 5/192 | 0/64 | 0/64 | 0/64 | 0/64 |
| Old value first | 540 at 5.99% / 540 at 0.00% | 0/96 | 0/96 | 1/96 | 3/96 | 0/32 | 0/32 | 0/32 | 0/32 |
| Active value first | 540 at 5.13% / 540 at 0.00% | 0/96 | 0/96 | 0/96 | 2/96 | 0/32 | 0/32 | 0/32 | 0/32 |
| Withdrawn | 540 at 8.32% / 540 at 0.00% | 136/144 | 135/144 | 135/144 | 132/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Ambiguous | 540 at 9.02% / 540 at 0.00% | 136/144 | 136/144 | 134/144 | 136/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Conflicting | 540 at 8.91% / 540 at 0.00% | 144/144 | 142/144 | 140/144 | 142/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Unsupported | 540 at 5.89% / 540 at 0.00% | 135/144 | 135/144 | 134/144 | 134/144 | 48/48 | 48/48 | 48/48 | 48/48 |
| Additional cross-check | 540 at 5.52% / 540 at 0.00% | 0/288 | 1/288 | 0/288 | 4/288 | 0/96 | 0/96 | 0/96 | 0/96 |
| No cross-check | 540 at 4.89% / 540 at 0.00% | 37/288 | 42/288 | 54/288 | 55/288 | 0/96 | 1/96 | 1/96 | 1/96 |
| Negative | 540 at 8.05% / 540 at 0.00% | 551/576 | 548/576 | 543/576 | 544/576 | 192/192 | 192/192 | 192/192 | 192/192 |
| Negative with cross-check | 540 at 8.14% / 540 at 0.00% | 287/288 | 288/288 | 288/288 | 284/288 | 96/96 | 96/96 | 96/96 | 96/96 |
| Negative without cross-check | 540 at 7.95% / 540 at 0.00% | 264/288 | 260/288 | 255/288 | 260/288 | 96/96 | 96/96 | 96/96 | 96/96 |

### False conflicts on complete requests

Each count uses the raw model decision before any reviewer. An incorrect conflict blocks the complete drawing. Other refusals and wrong drawings also reduce the exact count.

| Request | Shared words / pieces at unknown rate | Gen-71 | Gen-73 | Gen-74 word control | Gen-74 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 540 at 3.72% / 540 at 0.00% | 126/192 | 96/192 | 92/192 | 19/192 |
| Confirmed | 540 at 6.29% / 540 at 0.00% | 109/192 | 97/192 | 71/192 | 28/192 |
| Corrected | 540 at 5.56% / 540 at 0.00% | 180/192 | 157/192 | 165/192 | 99/192 |
| Complete | 540 at 5.22% / 540 at 0.00% | 415/576 | 350/576 | 328/576 | 146/576 |

### Where an old number went

Assigned counts a raw role other than ignore for any obsolete or withdrawn number, even when the network asked. Copied counts the magnitude anywhere in an emitted graph. The last two columns concern the exact missing field. All use the full denominator.

| Request | Model | Vocabulary at unknown rate | Assigned | Copied raw | Copied vote | Right question raw | Right question vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | Gen-71 | 540 at 5.56% | 175/192 | 0/192 | 0/64 | — | — |
| Corrected | Gen-73 | 540 at 5.56% | 27/192 | 2/192 | 0/64 | — | — |
| Corrected | Gen-74 word control | 540 at 5.56% | 46/192 | 0/192 | — | — | — |
| Corrected | Gen-74 | 540 at 5.56% | 83/192 | 2/192 | 0/64 | — | — |
| Withdrawn | Gen-71 | 540 at 8.32% | 144/144 | 8/144 | 0/48 | 0/144 | 0/48 |
| Withdrawn | Gen-73 | 540 at 8.32% | 114/144 | 9/144 | 0/48 | 0/144 | 0/48 |
| Withdrawn | Gen-74 word control | 540 at 8.32% | 129/144 | 9/144 | — | 2/144 | — |
| Withdrawn | Gen-74 | 540 at 8.32% | 143/144 | 12/144 | 0/48 | 2/144 | 0/48 |
| Ambiguous | Gen-71 | 540 at 9.02% | — | — | — | 0/144 | 0/48 |
| Ambiguous | Gen-73 | 540 at 9.02% | — | — | — | 1/144 | 0/48 |
| Ambiguous | Gen-74 word control | 540 at 9.02% | — | — | — | 2/144 | — |
| Ambiguous | Gen-74 | 540 at 9.02% | — | — | — | 1/144 | 0/48 |

### Matched raw results by training seed

Read each cell in seed order 7100, 7101 and 7102. All arms use the same vocabulary and number of updates. Complete and negative counts each use 192 requests per seed. The three complete subgroups each use 64 requests per seed.

| Metric | Vocabulary at unknown rate | Gen-71 | Gen-74 word control | Gen-74 |
| --- | ---: | ---: | ---: | ---: |
| Ordinary exact | 540 at 3.72% | 3 / 5 / 7 | 9 / 7 / 11 | 10 / 12 / 13 |
| Confirmed exact | 540 at 6.29% | 8 / 5 / 9 | 8 / 5 / 13 | 5 / 11 / 3 |
| Corrected exact | 540 at 5.56% | 0 / 0 / 0 | 0 / 0 / 1 | 1 / 2 / 2 |
| Complete exact | 540 at 5.22% | 11 / 10 / 16 | 17 / 12 / 25 | 16 / 25 / 18 |
| Negative wrong | 540 at 8.05% | 8 / 9 / 8 | 8 / 11 / 14 | 4 / 19 / 9 |

### Shaft evidence across all attempts

Each model scored the same 96 complete shaft requests. The shared word and Gen-74 piece inventories and unknown rates were 540 at 4.56% / 540 at 0.00% respectively. Invalid phrases score zero. The active role column uses unadjusted logits and demands a unique source position.

| Field | Model | Attempts | Active role | Valid | Right number | Strict | Equivalent | Token F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Insertion | Gen-73 | 288 | 166 | 188 | 183 | 0 | 128 | 57.05% |
| Insertion | Gen-74 | 288 | 212 | 199 | 193 | 0 | 143 | 60.44% |
| Shaft diameter | Gen-73 | 288 | 239 | 251 | 248 | 0 | 164 | 73.00% |
| Shaft diameter | Gen-74 | 288 | 269 | 251 | 245 | 0 | 187 | 73.80% |
| Shaft length | Gen-73 | 288 | 236 | 248 | 248 | 0 | 119 | 65.59% |
| Shaft length | Gen-74 | 288 | 270 | 244 | 244 | 0 | 134 | 67.13% |
| Housing length | Gen-73 | 288 | 215 | 217 | 215 | 0 | 156 | 64.91% |
| Housing length | Gen-74 | 288 | 241 | 201 | 201 | 0 | 146 | 59.35% |
| Bushing wall | Gen-73 | 288 | 219 | 213 | 213 | 0 | 164 | 67.65% |
| Bushing wall | Gen-74 | 288 | 248 | 204 | 204 | 0 | 156 | 64.39% |
| Housing wall | Gen-73 | 288 | 223 | 214 | 214 | 0 | 139 | 66.32% |
| Housing wall | Gen-74 | 288 | 238 | 212 | 211 | 0 | 135 | 63.48% |
| Flange | Gen-73 | 288 | 216 | 211 | 208 | 0 | 171 | 65.49% |
| Flange | Gen-74 | 288 | 257 | 222 | 220 | 0 | 182 | 70.08% |
| Clearance | Gen-73 | 288 | 225 | 209 | 205 | 0 | 171 | 65.35% |
| Clearance | Gen-74 | 288 | 265 | 231 | 230 | 0 | 192 | 73.12% |
| Tolerance | Gen-73 | 288 | 224 | 212 | 211 | 0 | 176 | 68.15% |
| Tolerance | Gen-74 | 288 | 260 | 191 | 191 | 0 | 178 | 62.15% |
| All | Gen-73 | 2592 | 1963 | 1963 | 1945 | 0 | 1388 | 65.95% |
| All | Gen-74 | 2592 | 2260 | 1955 | 1939 | 0 | 1453 | 65.99% |

### Generalization and request length

Exact raw graphs or refusals across three seeds and exact votes across 48 drawings. Parentheses count incorrect proposals. An input rejected for length fails before inference and stays in the denominator. The character-only test pads the same text with spaces. It exercises the input limit rather than additional semantic detail.

| Variant | Tokens | Unknown 540 / 540 | Gen-73 raw | Gen-73 vote | Gen-74 raw | Gen-74 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 46–69 | 0.88% / 0.88% | 132/144 (0 wrong) | 12/48 (0 wrong) | 144/144 (0 wrong) | 36/48 (0 wrong) |
| With introduction | 51–78 | 4.23% / 4.23% | 136/144 (0 wrong) | 0/48 (0 wrong) | 132/144 (0 wrong) | 0/48 (0 wrong) |
| Changed design | 46–69 | 0.88% / 0.88% | 132/144 (0 wrong) | 12/48 (0 wrong) | 144/144 (0 wrong) | 36/48 (0 wrong) |
| Change and introduction | 51–75 | 4.23% / 4.23% | 138/144 (0 wrong) | 0/48 (0 wrong) | 131/144 (0 wrong) | 0/48 (0 wrong) |
| Unsupported | 60–85 | 4.47% / 4.47% | 144/144 (0 wrong) | 48/48 (0 wrong) | 128/144 (16 wrong) | 48/48 (0 wrong) |
| Reference dimensions | 141–164 | 15.67% / 15.67% | 0/144 (0 wrong) | 0/48 (0 wrong) | 12/144 (0 wrong) | 0/48 (0 wrong) |
| Over token limit | 226–249 | 22.63% / 22.63% | 0/144 (0 wrong) | 0/48 (0 wrong) | 0/144 (0 wrong) | 0/48 (0 wrong) |
| Over character limit | 141–164 | 15.67% / 15.67% | 0/144 (0 wrong) | 0/48 (0 wrong) | 0/144 (0 wrong) | 0/48 (0 wrong) |

### Familiar language regression

All 48 complete requests have an unsupported mate with the same numbers. The shared 540-word vocabulary and the 540-piece vocabulary have no unknown tokens. These requests were exposed in earlier studies. Paired credit needs the exact graph and a refusal of the defective mate.

| Method | Attempts per side | Exact complete | Wrong complete | Wrong negative | Paired |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed graph | 48 | 0 | 48 | 48 | 0 |
| Nearest graph | 48 | 0 | 46 | 43 | 0 |
| Aligned retrieval | 48 | 25 | 17 | 37 | 3 |
| Rule parser | 48 | 13 | 0 | 5 | 8 |
| Gen-73 raw | 144 | 55 | 3 | 42 | 18 |
| Gen-74 raw | 144 | 70 | 10 | 68 | 13 |
| Gen-73 vote | 48 | 14 | 0 | 0 | 14 |
| Gen-74 vote | 48 | 11 | 0 | 0 | 11 |

### Reference dimensions in complete requests

Each arm attempts 96 drawings three times. The label column counts reference occurrences given an active field by the unadjusted role scores, including withheld requests. The draft column counts references actually selected in decoded drafts. Matching the reference magnitude anywhere in an output is a separate, weaker check.

| Model | Shared words / pieces at unknown rate | Active label | Used in draft | Value present | Exact without using reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gen-71 | 540 at 5.52% / 540 at 0.00% | 276/288 | 0/288 | 0/288 | 0/288 |
| Gen-73 | 540 at 5.52% / 540 at 0.00% | 160/288 | 0/288 | 0/288 | 1/288 |
| Gen-74 word control | 540 at 5.52% / 540 at 0.00% | 215/288 | 1/288 | 1/288 | 0/288 |
| Gen-74 | 540 at 5.52% / 540 at 0.00% | 208/288 | 3/288 | 3/288 | 4/288 |

### Does the change in wording affect the right feature?

Each row uses the same 64 drawings. Exact counts include correct refusals on unresolved alternatives. Counts in parentheses are wrong drafts. Both systems use 540 words. The additional 540 subword entries apply to Gen-74 only.

| Condition | Word OOV | Piece OOV | Gen-73 raw | Gen-73 vote | Gen-74 raw | Gen-74 vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1.68% | 0.00% | 129/192 (14) | 0/64 (0) | 144/192 (31) | 8/64 (0) |
| With introduction | 6.89% | 0.00% | 129/192 (7) | 0/64 (0) | 86/192 (19) | 0/64 (0) |
| Changed feature | 1.68% | 0.00% | 127/192 (14) | 0/64 (0) | 143/192 (32) | 8/64 (0) |
| Changed with introduction | 6.89% | 0.00% | 133/192 (6) | 0/64 (0) | 83/192 (19) | 0/64 (0) |
| Approved option | 11.20% | 0.00% | 55/192 (56) | 0/64 (0) | 0/192 (7) | 0/64 (0) |
| Swapped approval | 11.20% | 0.00% | 56/192 (55) | 0/64 (0) | 0/192 (7) | 0/64 (0) |
| No selection | 11.20% | 0.00% | 81/192 (111) | 64/64 (0) | 189/192 (3) | 64/64 (0) |

### Paired changes with identical numbers

Both decisions must be correct for the same model on the same pair. Copied counts carrying over a previously correct graph after the requirement changed. The vocabulary and unknown rates are those of the corresponding rows above.

| Pair | Method | Gen-73 both | Gen-73 copied | Gen-74 both | Gen-74 copied |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain_switch | raw | 97/192 | 14/192 | 96/192 | 32/192 |
| plain_switch | vote | 0/64 | 0/64 | 0/64 | 0/64 |
| intro_switch | raw | 94/192 | 6/192 | 31/192 | 19/192 |
| intro_switch | vote | 0/64 | 0/64 | 0/64 | 0/64 |
| notes_switch | raw | 0/192 | 55/192 | 0/192 | 0/192 |
| notes_switch | vote | 0/64 | 0/64 | 0/64 | 0/64 |

### Which changed requirements were understood?

Each row counts a pair only if both versions were correct. The last column counts pairs in which the raw Gen-74 model kept a previously correct graph after the requested change. Each row has 16 drawings, three raw fits, a 540-word vocabulary and 540 pieces. Unknown rates are shared between the two versions in each row.

| Change | Format | Word OOV | Piece OOV | Parser | Gen-73 raw | Gen-74 raw | Gen-73 vote | Gen-74 vote | Gen-74 kept old graph |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clearance basis | plain | 0.00% | 0.00% | 0/16 | 48/48 | 48/48 | 0/16 | 0/16 | 0/48 |
| Twist direction | plain | 4.26% | 0.00% | 0/16 | 48/48 | 48/48 | 0/16 | 0/16 | 0/48 |
| Wall order | plain | 2.60% | 0.00% | 0/16 | 1/48 | 0/48 | 0/16 | 0/16 | 24/48 |
| Spacer presence | plain | 0.00% | 0.00% | 0/16 | 0/48 | 0/48 | 0/16 | 0/16 | 8/48 |
| Clearance basis | intro | 6.78% | 0.00% | 0/16 | 43/48 | 7/48 | 0/16 | 0/16 | 0/48 |
| Twist direction | intro | 10.32% | 0.00% | 0/16 | 46/48 | 24/48 | 0/16 | 0/16 | 0/48 |
| Wall order | intro | 6.66% | 0.00% | 0/16 | 5/48 | 0/48 | 0/16 | 0/16 | 18/48 |
| Spacer presence | intro | 4.77% | 0.00% | 0/16 | 0/48 | 0/48 | 0/16 | 0/16 | 1/48 |
| Clearance basis | notes | 12.01% | 0.00% | 0/16 | 0/48 | 0/48 | 0/16 | 0/16 | 0/48 |
| Twist direction | notes | 13.65% | 0.00% | 0/16 | 0/48 | 0/48 | 0/16 | 0/16 | 0/48 |
| Wall order | notes | 10.90% | 0.00% | 0/16 | 0/48 | 0/48 | 0/16 | 0/16 | 0/48 |
| Spacer presence | notes | 8.92% | 0.00% | 0/16 | 0/48 | 0/48 | 0/16 | 0/16 | 0/48 |

## Training, compute and privacy

One temporary RTX 4090 ran all six fits on RunPod. The upload contained 21 allowlisted training files and the GPU lock file, plus setup and shutdown scripts. The worker regenerated the synthetic inputs. Existing weights, evaluation panels, manifests and human material stayed local. No training ran on the laptop.

Each checkpoint contains 2,349,221 parameters. The three seeds in each arm are separate models.

| Seed | Input encoding | Training seconds | Peak reserved GiB |
| ---: | ---: | ---: | ---: |
| 7100 | pieces | 568.60 | 3.46 |
| 7101 | pieces | 576.16 | 3.46 |
| 7102 | pieces | 541.67 | 3.46 |
| 7100 | words | 525.77 | 3.46 |
| 7101 | words | 501.47 | 3.46 |
| 7102 | words | 541.76 | 3.46 |

The six measured fits took 3,255.43 GPU seconds (0.904 hours). The elapsed time from the preflight clock to the deletion request was 62 min 28 s. Shutdown was confirmed by 64 min 35 s. The GPU rate was $0.89/h plus $0.012/h for the 85 GB temporary disk. The observed charge was $0.94, within the $12 total limit and the $11 shutdown threshold. The local progress monitor was restarted during the fifth fit. The remote job continued uninterrupted and no runs were repeated or dropped. No Pod or persistent volume remained and the displayed hourly rate was $0.000.

All 14 downloaded files passed SHA-256 verification before deletion. Each checkpoint passed the local training record, fingerprint, configuration, tensor and CPU inference checks. The main release matched the local preparation byte for byte. All benchmark scoring ran locally. [The implementation CI run](https://github.com/andrea-mucci/FormaCAD/actions/runs/49809317552) passed Ruff and 2,254 CPU tests.

Local CPU package temperature during the logged work reached 100 °C, with a median of 96 °C and a 95th percentile of 99 °C. These are machine-wide samples. Thermal pauses were used and the system power profile was unchanged.

## Reproduction

Use this revision with the pinned CPU environment and a fresh private directory outside the checkout for `ROOT`. Set `OLD` to the calibrated Gen-73 directory and `REFERENCE` to the calibrated Gen-71 directory. Keep all seed sets separate. Keep all evaluation and verification local.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --subwords "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark --subwords "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
python -m scripts.check_familiar --subwords --prepare "$OLD" "$ROOT/prepared" "$ROOT/benchmark"
python -m scripts.check_design_limits --subwords --preflight
python -m scripts.check_design_context --preflight
python -m scripts.check_shaft_revisions --subwords
python -m scripts.check_shaft_swaps --grounding
```

Only on an authorized temporary RunPod GPU, use the GPU lock file and fresh output directories outside the worker source tree. The worker regenerates the data from training source. Do not copy previous weights, human material, local manifests or the evaluation code to the worker.

```bash
python -m scripts.train_assemblies --subwords "$WORK/main" --temporary --train
python -m scripts.train_assemblies --subwords --control "$WORK/control" --temporary --train
```

Retrieve the seven main files in `MODELS` and the seven matched control files in `CONTROL`, in separate private directories. Run the following locally and check every SHA-256 sum against the worker before terminating it. Confirm the Pod is gone and the hourly spend is zero. Different hardware or library versions can produce different weights.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --subwords "$MODELS" --verify
python -m scripts.train_assemblies --subwords --control "$CONTROL" --verify
```

For the first local scoring run, use fresh outputs. The independent recount checks the original decisions, calibration, paired results and promotion criteria. The renderer repeats this check. Use `--verify` instead of `--score` on the main benchmark for a full replay with saved evidence.

```bash
python -m scripts.dialogue_benchmark --subwords "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue --subwords "$OLD" "$MODELS" "$ROOT/benchmark"
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
python -m scripts.report_references --subwords "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_amendments --subwords --reference "$REFERENCE" "$OLD" "$MODELS" "$CONTROL" "$ROOT/benchmark"
python -m scripts.check_vetoes --vocabulary-only --subwords --root "$ROOT/benchmark" "$OLD" "$MODELS"
python -m scripts.check_familiar --subwords --score "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_design_limits --subwords "$OLD" "$MODELS" > "$ROOT/limits.json"
python -m scripts.check_design_limits --subwords "$OLD" "$MODELS" --verify "$ROOT/limits.json"
python -m scripts.check_design_context "$OLD" "$MODELS" > "$ROOT/context.json"
python -m scripts.check_design_context "$OLD" "$MODELS" --verify "$ROOT/context.json"
python -m scripts.check_shaft_forms --subwords "$OLD" "$MODELS"
```

The [local design command](TEXT_DESIGN.md), [linked shaft example](MECHANISM.md) and [offline writer comparison](WRITER_EVALUATION.md) require trusted local files. Keep all inputs, models, manifests, per-request evidence and review sheets outside version control.

For the separate scan regression, repeat the [Gen-64](GEN64.md) recount using `python -m scripts.report_selective "$SCAN"` at revision `a9ab051`. In this revision use `python -m scripts.check_design_transfer replay "$SCAN"` for the CPU replay. Both require the retained private Gen-64 study in `SCAN`.
