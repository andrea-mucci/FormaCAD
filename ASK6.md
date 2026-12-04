# Learned clarification in Gen-6

The [decision module](cadbench/ask6.py) runs after geometry selection and the [Gen-5 rules](POLICY5.md). It learns which field value a sentence supports, including a class for missing or conflicting information. A separate decision compares that prediction with the proposed default. This approach preserves both candidate designs and gives a reviewer an explanation when a question stays open.

## Scope

* Automatic resolution requires exactly two candidates with the same numerical graph, ordered measurement bindings and sources. They must differ only in one slot direction or one reflection setting. Gen-5 must have aligned both coordinates of every feature to the original instruction sentences.
* The network reads the sentence for the disputed feature. It predicts one of seven labels covering horizontal and vertical slots, four reflection settings including no reflection, and an ask class. The predicted value must agree with the current default. The program never ranks or edits the competing designs at this step.
* A separate lexical check requires a single recognized direction or reflection cue. Expanded readings, alternatives and uncertainty markers keep the question open. The uncertainty check can reopen a choice previously suppressed by Gen-5. When no competing design exists, this module cannot create one.
* The calibrated score cutoff is 0.95. It is a selection heuristic. A score of 0.95 does not imply a 95% chance of correct intent. Every automatic choice still needs review. Inspect the proposal's `policy.learned` for the reason and, when the classifier ran, the prediction, alternatives and score.

## Training and validation

The [generator and trainer](cadbench/ask6_train.py) provide the complete supervision. An AI author wrote cue phrases and carrier sentences with labels for their intended meaning. No CAD benchmark outcome, user decision or private record trains the network. Historical wording informed the choice of supported disagreements and vocabulary. Historical scores therefore measure development coverage.

The 98,695-parameter classifier uses a 2,048-dimensional hashed representation, 48 hidden units and a seven-class output. It ignores numerical magnitudes. Word spans of up to four tokens encode context. Spans within direction phrases receive stronger input weight in the same vector. Training uses 28 epochs of AdamW with cross-entropy. The threshold must exceed the largest eligible incorrect calibration score, rounded up to the next thousandth, with a minimum of 0.95. If necessary, a threshold above one disables new automatic choices.

An initial context-only version confused coordinate mentions with direction cues. Its validation cutoff reached 1.0. Only six of 444 development sentences cleared that cutoff. Inspecting those aggregate results and calibration errors led to stronger weighting of directional spans and additional checks for edge descriptions. Treat the following sentence sets as development diagnostics. Their wordings repeat heavily.

| Synthetic split | Sentences | Correct top class | Supported field | Incorrect support |
|---|---:|---:|---:|---:|
| Training | 1,920 | — | — | — |
| Calibration | 360 | 360 | 262 | 0 |
| Different sentence frames, familiar cues | 360 | 360 | 262 | 0 |
| Different sentence frames and cue phrases | 84 | 51 | 33 | 0 |

No normalized sentence repeats between splits. The 84 new-cue rows contain only 14 phrases in six contexts each. The [report](results/gen6/ask6.json) measures eligible predictions before checking the proposed default. An actual question can be removed only when the default agrees. Zero observed errors on these samples gives no guarantee on ordinary language.

## Controlled choices after freezing the classifier

The same AI author then wrote [24 additional prompts](cadbench/ask6_pairs.py) for one plate. Each supplies a pair of actual OCCT-checked candidate solids in both orders. These tests bypass parsing to isolate clarification. Twelve prompts indicate one intended design. Twelve deliberately leave the choice open. This produces 48 correlated decisions. The two policies see identical candidates.

| Outcome | Gen-5 | Gen-6 |
|---|---:|---:|
| Opened directly with the intended default when available | 1/12 | 9/12 |
| Asked when the default was wrong | 12/12 | 12/12 |
| Asked on deliberately uncertain wording | 22/24 | 24/24 |
| Incorrect automatic choices across all orders | 2 | 0 |

The two recovered uncertainty cases came from the wording veto. The eight additional direct matches came from the learned decision. See [each decision](results/gen6/ask6-pairs.json). These controlled results cannot establish performance for independent writers, new feature families, ambiguous numerical dimensions or incomplete candidate sets. A future evaluation should split actual clarification outcomes by both writer and layout, and compare learned scores with a phrase lookup on the same supported disagreements.

## Reproduce

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m cadbench.ask6_train --verify
"$py" -m cadbench.ask6_pairs | cmp - results/gen6/ask6-pairs.json
"$py" -m unittest tests.test_ask6
```

Verification refits from the generated labels and checks weights and report consistency. To create a new checkpoint, omit `--verify` and supply `--weights` and `--output` paths. Different numerical libraries can change exact scores.
