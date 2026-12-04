# When Gen-5 asks a question

Two plausible solids can differ because one parser missed a clear instruction. For example, “mirror the hole across the X axis” changes the sign of Y. If the first candidate does this and the only other candidate makes one hole, the designer can proceed directly to review. If the prompt offers a choice of axes, the question stays open.

## Decision

The [policy](cadbench/policy5.py) runs after geometry selection. It never changes the proposed design, numbering or rank. The original candidates stay in the JSON. A direct result still requires design review.

1. Keep explicit alternatives, expanded readings and recognized uncertainty open. Locate the selected program's measurement bindings in order. Require the X and Y parameters of each feature to map uniquely to one sentence per feature in construction order.
2. Read a small vocabulary of explicit operation, reflection and reference phrases in those sentences. Abstain on conflicting cues or a mismatch with the selected candidate.
3. Remove the blocking choice only when every other candidate contradicts at least one such fact. A feature count difference qualifies only when each aligned sentence names a recognized operation. If the first candidate disagrees, keep the choice open even if a later candidate looks better.
4. Separately remove a repeated reflection reminder when the direction is explicit and matches the selection. Preserve unrelated review notes. Inspect the proposal's `policy` object for the action, aligned evidence, conflicts by alternative ID and removed text.

The policy uses rules. Training confidence on historical outcomes would reuse evaluation labels. There are few independently observed human decisions about when questions are useful. Collect those decisions across writers and layouts before fitting a confidence threshold.

## Isolated replay

The [audit](results/gen5/policy.json) holds Gen-4 proposals fixed. It measures only the effect of the policy. The historical cases informed rule design and are development results. Candidate correctness comes from existing CAD and edit comparisons. It does not measure user satisfaction.

| Saved cases | Questions before | Questions after | Correct newly direct designs |
|---|---:|---:|---:|
| Historical | 173 | 32 | 141/141 |
| Earlier operations | 5 | 4 | 1/1 |
| Published examples | 1 | 0 | 1/1 |
| Placement probes | 4 | 4 | No change |

Historical matches without a blocking choice rose from 516 to 657 of 696. Three previously incorrect direct designs remain incorrect. The two incorrect historical defaults with alternatives still require a choice. The policy also removed 311 historical reflection reminders, counted separately from blocking choices.

For each of the 143 resolutions, switching the proposed selection to candidate two kept the question open. Appending an explicit doubt also kept all 143 questions open. These are controlled changes to the gate inputs. They do not exercise parsing. The full Gen-5 benchmark measures the integrated system.

The phrase list misses unfamiliar wording and can misread scope. Alignment relies on the selected program and ordered feature descriptions. The check does not prove every dimension, binding or relation correct, and cannot recover missing candidates. The compact Gen-4 records omit some reading metadata, so use the integrated benchmark for actual behavior.

```sh
.venv/bin/python -m unittest tests.test_policy5
.venv/bin/python -m cadbench.policy5_eval | cmp - results/gen5/policy.json
```
