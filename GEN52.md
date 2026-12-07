# Gen-52 · Does the first turn change the edit?

**Keep manual review. F-02 remains open.** Conversation history helped on a synthetic test. The primary fit still misread corrections, reversals and cancellations. The [independent writer pilot](HUMAN_DIALOGS.md) has zero completed packets. The [audit register](AUDIT_STATUS.md) remains at six of sixteen corrective findings resolved within scope.

## What changed

A separate 66,943-parameter classifier learns from scratch on 1,024 synthetic dialogues across 128 box designs. It encodes UTF-8 bytes, adds turn embeddings, pools local convolution features and attends across both turns with two transformer layers. It predicts one of six signed dimension changes or withholds. A separate equal-size fit sees only the reply. Neither sees the assignment, design, magnitude or case order. The historical five-intent channel model cannot express these edits and remains unchanged.

The [review command](DIALOG_REVIEW.md) binds both turns, the supplied positive millimetre step, original single-bore box, weights and exact proposed change. Width, height and bore diameter are the only targets. The kernel updates linked through depth. A separate explicit digest reply is needed to export an unapproved copy. The model does not read dimensions from prose, reconstruct a source or generate a clarification. Withholding on ambiguity and cancellation earns the same score.

## Frozen comparison

See the [panel](DIALOG_PROTOCOL.md) and [study specification](DIALOG_STUDY.md). The test has 384 attempts on 48 new synthetic designs, including 288 requested edits and 96 required refusals. Each correct decision requires the exact requested edit and resulting program or a justified refusal. The supplied program makes the reconstruction ladder inapplicable. The table includes every language control. Byte vocabulary is 256 with 0% unknown for both learned inputs. Word counts and unknown token percentages describe the text available to each arm. The constant ignores that text.

| Method at 0.90 | Training words / unknown | Exact of 384 | Proposed | Wrong proposals | Correct refusals of 96 | Both opposites correct of 48 |
|---|---:|---:|---:|---:|---:|---:|
| Always withhold | 28 / 37.54% | 96 | 0 | 0 | 96 | 0 |
| Trigram retrieval | 28 / 37.54% | 207 | 242 | 113 | 78 | 17 |
| Rules, reply | 27 / 41.41% | 108 | 12 | 0 | 96 | 0 |
| Rules, both | 28 / 37.54% | 144 | 48 | 0 | 96 | 11 |
| Reply 5201 | 27 / 41.41% | 162 | 79 | 13 | 96 | 0 |
| Both 5201, primary | 28 / 37.54% | 232 | 192 | 40 | 80 | 17 |
| Reply 5202 | 27 / 41.41% | 174 | 87 | 9 | 96 | 0 |
| Both 5202 | 28 / 37.54% | 279 | 277 | 76 | 78 | 22 |

For these same vocabularies, the paired improvement over reply alone was 18.23 percentage points (95% design bootstrap interval 13.02 to 23.70) and 27.34 points (23.70 to 30.99). The primary advantage over retrieval was 6.51 points (2.60 to 10.16). Shared templates make these intervals unsuitable for claims about new speakers. On validation, retrieval won with 126/192 against 99 and 116 for both-turn fits (28 words, 36.89% unknown). Reply-only fits reached 83 and 76 (27 words, 36.46% unknown). Both validation byte unknown rates were zero. No seed or cutoff was selected on either panel.

For the primary test fit (256 bytes, 0% unknown, 28 words, 37.54% unknown), 76/96 explicit corrections and 30/96 reversals were correct. It withheld on 48/48 ambiguous cases but only 32/48 cancellations. Confidence was unreliable. At cutoffs 0, 0.50, 0.75, 0.90, 0.95 and 1, wrong proposals divided by proposals were 64/231, 64/231, 48/208, 40/192, 34/180 and undefined at zero proposals. The private summary includes every curve and denominator.

## Change after inspecting failures

The experimental interface now stops on explicit structured cancellation and recognizes a short list of English stop cues before inference. The following is a **post hoc regression** on reused text (256 bytes, 0% unknown, 28 words, 37.54% unknown). Primary exact decisions rose to 248/384 with 24 wrong among 176 proposals. Replication reached 297/384 with 58 wrong among 259. Both withheld on all 96 required cases. The rule can miss paraphrases or block a legitimate correction. These gains belong to the rule. No automatic editing is justified.

**STEP round-trip.** OCCT reopened all 267 distinct proposed test solids and 141 validation solids across arms and thresholds, including unintended edits. Repeated identical programs share one check. No physical measurements were taken.

## Reproduction and next decision

Use the locked CPU environment and fresh private paths outside version control. Run from the checkout with its root on the Python import path.

```sh
umask 077
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.eval.dialog "$MODELS"
python -m formacad.eval.dialog "$MODELS" "$STUDY"
python -m formacad.eval.dialog "$MODELS" "$STUDY" --verify
```

The second local fit matched all four tensor fingerprints, predictions and aggregates. A clean CPU environment verified the replay and passed 1,579 tests with zero skips. Ruff passed. Single-dialogue inference reproduced all 1,152 batched stop-rule decisions across both panels and seeds. A synthetic review also exercised the bound export with a fitted checkpoint. The added stop comparison left the original results unchanged. The private human panel binds weights and scoring code before collection. Test that panel once and retain every disagreement. While collection is pending, prioritize routing observations into editable programs and testing the incremental value of learned reconstruction under F-01, F-03 and F-04.
