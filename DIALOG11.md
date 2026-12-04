# Contextual editing in FormaCAD Gen-11

The local conversation combines a learned numeric edit reader with the [Gen-10 command grammar](DIALOG10.md). The reader can return to an earlier dimension after a different feature has been edited. Follow-up messages are interpreted one at a time against a reviewed graph. The supported geometry remains centered, unmirrored plate features with separately named editable fields.

## Try it

After [local setup](README.md#run-locally), start from a reviewed design. Choose a fresh private output folder.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
"$py" -m cadbench.chat11 --reviewed results/gen10/conversation/initial.json --output runs/talk11
```

Enter these lines in order.

```text
Set hole Y to -8 mm
Set boss height to 6 mm
Could you make the previous dimension -12 mm instead?
Add two millimetres to it please
/fields
/quit
```

The first two turns use the explicit grammar. The third returns to the hole Y coordinate. The fourth changes it to −10 mm. The window follows at −10 mm and the boss moves to +10 mm. The boss height remains 6 mm. Check the displayed command, changed dimensions and preview. An accepted interpretation can still differ from what you meant.

Resume with `--resume runs/talk11/turn-004/session.json` in place of `--reviewed`, using another output folder. Gen-11 replays the original instructions and compares the complete state, including model traces. If you change model versions or start from a Gen-10 session, save the reviewed design with its original version and start a new conversation. Keep sessions private because they include the design, messages and undo history.

## What the model learns

The [edit reader](cadbench/edit11.py) is a 54,541-parameter transformer trained from scratch. It uses two encoder layers, width 48, four attention heads and a 96-unit feed-forward layer. The input combines the normalized utterance with four reference slots. Two carry the roles of the last and previous distinct fields edited on the active undo branch. Two represent a named feature or a field with no named owner. The transformer predicts three decisions.

1. Set, increase, decrease or decline.
2. Which reference slot to use, via learned attention from the pooled edit token to contextual slot embeddings.
3. Which field to edit, including implicit roles such as the Y coordinate in “increase it”.

The model sees field roles and a placeholder for an explicitly named feature. A separate parser retains the actual owner and copies a single length, including its sign and unit. It accepts digits, simple fractions and a limited set of English number words. Bare lengths use millimetres. Horizontal motion follows X and vertical motion follows Y in the plate drawing. Use an explicit named coordinate if the direction could be misunderstood.

The [trainer](cadbench/edit11_train.py) generates 12,000 synthetic token sequences from intent templates with varied references, field roles and wording. These are examples of language and memory, without CAD geometry or independent human authorship. The optimizer sums three cross-entropy losses. It uses AdamW, a learning rate of 0.0025, gradient clipping at 1, batches of 96, nine epochs and seed 11041. No pretrained weights were used.

## How a turn is applied

The [conversation engine](cadbench/dialog11.py) first runs established commands. Clarification answers, undo, cancellation, links, arithmetic expressions and successful explicit changes stay on that path. Explicit numeric failures cannot be reinterpreted as a different target to get a valid solid.

For other rejected messages the neural reader can propose a numeric command. It checks for a single length, supported wording, explicit field consistency, a usable reference and agreement with direction cues. It declines predictions with low scores on any head using a heuristic threshold of 0.72. Scores are uncalibrated. These checks are incomplete and can reject valid wording. Use one change per message.

A unique field compiles to a named parameter command. Multiple matching fields can trigger the ordinary clarification dialogue. Each accepted graph must pass the existing dependency and solid checks, including saved edit variants. Failed turns preserve the graph, focus and pending question. The history records the original words, route, interpreted command, model trace where available, changes and graph digest. A rejected numeric proposal can still supply the requested value for an explicit geometry correction search.

“Previous” refers to the previous distinct edited field. Undo restores the prior focus. The model has no unrestricted dialogue memory. Repeating a field does not create a new distinct reference. Use explicit feature names or parameter keys when several earlier edits could be intended.

## Evaluation

| Evaluation | Gen-10 | Gen-11 |
|---|---:|---:|
| Expected actions in seven original scripts | 40/40 | 40/40 |
| Matching final and edited solids in those scripts | 17/17 | 17/17 |
| Exact edits on twelve earlier paraphrases | 6/12 | 9/12 |
| Exact edits on nineteen additional valid branches | 0/19 | 18/19 |
| Correct actions on thirteen additional controls | 12/13 | 13/13 |
| All additional branch outcomes | 12/32 | 31/32 |

Neither version applied a wrong change in the two phrasing checks. Gen-10 refused all 32 additional branches, including a case that required clarification. Gen-11 asked the intended question and refused the twelve other controls. It declined one valid request to move the hole along X. On the earlier paraphrases Gen-11 asked one question and declined two messages. The learned route covers single numeric edits. Use explicit syntax for live links.

With memory, all three raw predictions matched the synthetic targets on 512/512 probes. Masking the two field roles reduced that count to 390/512. On 83 implicit references without canonical field names or direction words, field accuracy fell from 83/83 to 8/83. The generator is narrow, and the near-perfect full-context result reflects that simplicity.

The [comparison](results/gen11/dialog.json) reruns both versions against the same reviewed starting graphs. The earlier scripts exercise questions, refusals, recovery, linked edits and undo. Their final solids and edit probes are checked against independently specified graphs. The twelve earlier paraphrases are known development examples. The [additional branches](cadbench/dialog11_cases.py) were AI-written before training. Their contexts and wording were available during implementation of the lexical guards. Treat all of these as development results. No independent conversations were submitted.

Each branch starts from a fresh copy of its stated context. A valid edit must produce the exact target graph. The engine checks solids before accepting it. A control must produce the expected refusal or specific clarification choices and preserve the graph. The report counts wrong applied changes separately. The overlap check compares normalized wording and memory tokens to training before vocabulary lookup. Prompts that cannot be tokenized are recorded separately. One earlier paraphrase (“Move it down two millimetres”) repeated a complete training input after normalization. Gen-11 solved it. Excluding it gives 6/11 for Gen-10 and 8/11 for Gen-11. Among the additional branches, 27 tokenized without repeating a normalized training phrase and five did not tokenize. Templates, words and designs can overlap even when token sequences differ.

The memory diagnostic measures raw head predictions on 512 additional synthetic sequences with unique inputs excluded from training. It bypasses lexical checks and CAD execution. Replacing both memory fields with empty slots tests whether the reader uses their content. The masked inputs can be unusual compared with training. These counts cannot establish performance on independent writers.

## Reproduce

Run from the repository root. The benchmark loads the published checkpoint. The optional refit writes a separate file and uses two CPU threads.

```sh
mkdir -p runs
"$py" -m cadbench.dialog11_eval > runs/dialog11.json
cmp runs/dialog11.json results/gen11/dialog.json
"$py" -m unittest tests.test_dialog11
"$py" -m cadbench.edit11_train --output runs/refit-edit11.pt
```

To compare a refit on a single instruction, pass the new path to `cadbench.edit11.predict(state, text, path)`. This returns a proposed explicit command and trace. Run the normal conversation checks before using any proposed change.
