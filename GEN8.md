# FormaCAD Gen-8

Gen-8 reads a dimensioned plate request, identifies which words describe each feature and turns those assignments into an editable program. It can read coordinate pairs, dimensions before a feature name and references to earlier features. You can inspect the words it used before approving a design.

## Try a linked design

Follow [local setup](README.md#run-locally). Native export also needs [FreeCAD](FREECAD.md). Run from the repository root with fresh output directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
prompt='Plate 124 x 72 x 9 mm. Put a 10 mm through hole at (-32, 6). Then make a window at X 26, Y same as the first, length 18, width 12.'
"$py" -m cadbench.cad_request propose "$prompt" --mode gen8 --output runs/my-gen8
```

Open the review page and expand **Check how the model read your words**. Select the window's Y field to see the reference. Change the hole's Y coordinate and watch both centers move. The highlighted evidence describes the initial prediction. Inspect the updated dimensions and preview before confirming. Download the reviewed JSON, then substitute its path below.

```sh
"$py" -m cadbench.cad_request export /path/to/reviewed.json --edit f1_y=-11 --output runs/my-export8
```

The repository includes the [original prediction](results/gen8/linked/proposal.json), [offline editor](results/gen8/linked/review.html), [FreeCAD document](results/gen8/demo/part.FCStd), [CadQuery program](results/gen8/demo/part.py), [STEP solid](results/gen8/demo/part.step) and [OCCT checks](results/gen8/audit.json). Download HTML files to use them locally. The example tests three edits and both native formats are reimported in the test suite.

## Which model runs?

* `gen8` preserves the complete Gen-7 multi-feature reading when available. Otherwise it tries the new conversational reader. Earlier specialized parsers still participate in candidate selection and clarification. The selected route identifies the source. The default automatic mode is unchanged.
* `gen8-whole` isolates the conversational reader. Both modes validate solids and require review. A `model8` proposal records operation and dimension assignments, copied values, live references and character offsets in the interpreted text. Replay rebuilds the named graph from those assignments.
* The [reader](MODEL8.md) has 68,508 parameters and was trained locally from scratch on 4,800 synthetic examples. It predicts labels and links across a complete description. A deterministic compiler groups fields, converts units and builds the program. Retaining the earlier generators lets us measure whether better interpretation helps before increasing model size.
* Use a plate followed by two or three separate holes, rectangular through windows, round pockets or bosses. Keep each feature's details together. Use explicit signed center coordinates, attach signs to numbers and label every value when mixing units. Cross-feature references support matching fields and opposite coordinates. Complex attachments and patterns still depend on earlier routes. Unsupported instructions may be missed. Always inspect the graph even when the solid passes.

## Results

| Requests | Gen-7 | New reader alone | Full Gen-8 |
|---|---:|---:|---:|
| New conversational descriptions | 0/8 | 2/8 | 2/8 |
| New compact descriptions | 0/8 | 6/8 | 6/8 |
| New mixed-unit descriptions | 8/8 | 8/8 | 8/8 |
| New controls blocked | 16/16 | 16/16 | 16/16 |
| Valid original verified and altered control blocked | 8/16 | 11/16 | 11/16 |
| Earlier wording examples used during development | 5/12 | 10/12 | 9/12 |
| Earlier synthetic multi-feature descriptions | 128/128 | 40/128 | 128/128 |

All eight additional verified designs came from the new reader. The complete pipeline returned no wrong direct designs on the 24 new valid descriptions. It refused the remaining eight. It asked two blocking questions and refused fourteen controls. The paired row counts the same controls again, this time requiring success on the corresponding valid description too.

The standalone reader loses substantial coverage on the earlier restricted grammar. In one compact development case it produced the correct design while the combined pipeline asked for clarification. These results support keeping both paths available.

The [historical comparison](results/gen8/summary.json) recomputed all 1,249 cases. Every pass, failure and blocking choice matched Gen-7. One transfer case switched to the conversational reader. The earlier routes handled the rest. Historical direct matches remained 666/696, including no credit for provisional choices. Three incorrect direct proposals remain in that suite. The advanced comparison stayed at 72/72 and transfer reimports at 7/7.

The [training audit](results/gen8/corpus.json) checked the annotations and built the nominal OCCT solid for all 4,800 public examples. All passed. This audit does not verify arbitrary edits or printability. A second CPU fit using the published generator reproduced the checkpoint byte for byte. The runs took approximately two to three minutes each with three CPU threads and other work sharing the machine. No paid GPU was used.

### What the new checks caught

I changed one phrase at a time in the linked example. The initial reader silently treated a square hole as round, ignored a request to round the corners and turned both “independent of the first” and “twice the first” into a negative link. These are meaningful errors even when OCCT returns a valid solid.

The revised checks require explicit evidence for sign reversal and block more unsupported arithmetic, shapes and finishes. The [initial run](results/gen8/check-initial.json) passed 10/14. The [revised run](results/gen8/check.json) passed both valid requests and blocked all twelve controls. These examples informed the changes. The checks can also reject valid descriptions containing words such as “independent”. They cannot catch every omitted instruction.

The model weights stayed fixed. The [initial wording comparison](results/gen8/wording8-initial.json) and [released comparison](results/gen8/wording8.json) preserve both runs. To reproduce the initial behavior, use a separate clean checkout, apply `git apply -R results/gen8/guards.patch`, then rerun the wording and development checks there.

### How much was familiar?

All eight new layouts use familiar operation orders. Seven share the same named link structure and operation sequence as training designs when dimensions are ignored. None repeats an entire training graph or encoded prompt. The new examples were AI-written and fixed before the separate evaluator inspected the reader. The 24 descriptions paraphrase just eight designs.

The [wording protocol](WORDING8.md) separates verified designs, wrong direct answers, questions and refusals. The [overlap audit](results/gen8/overlap.json) checks exact text, the actual token IDs after masking numbers and unknown words, named graphs, graph structure without driver magnitudes and operation order. It compares against the new reader's public training data. A new sequence can reuse familiar phrases. The wording report also checks the two public training generators separately.

## Collect independent human requests

No new volunteer descriptions were available for this release. The [private training workflow](HUMAN8.md) accepts original descriptions paired with reviewed graphs. A reviewer marks operations, measurements, units and references directly in the submitted wording. Training no longer requires a successful Gen-7 parse. The tool checks authorization flags, annotations, geometry and split separation. Evaluation retains unsupported wording. Keep private submissions and derived weights local.

Use the [contributor form](scripts/human7.html) and [annotation editor](scripts/annotate8.html) offline. For a private checkpoint, add `--language-weights runs/private8/fit/model8.pt` to the proposal command. Use `gen8-whole` to isolate its effect. Only load trusted checkpoints.

## Next experiment

Prioritize descriptions from independent writers, especially ones that introduce positions before naming a feature or describe several links in a later sentence. Keep a writer and layout holdout untouched. Compare the released reader with a private refit using the same prompts. Track wrong direct returns alongside verified edits, refusals and answered questions. A useful architectural experiment would predict the owner and source of each field directly, allowing a later phrase to refer back across feature boundaries. Measure that change before increasing parameter count.

## Reproduce

Supply the [seven pinned transfer originals](TRANSFER2.md) together in a folder. The historical runner checks their hashes, reruns inference and applies each suite's original scoring procedure without reusing earlier scores. Earlier reference graphs and expected outcomes remain fixed. Some suites compare named graphs, others rebuild solids or test clarification.

```sh
mkdir -p runs
"$py" -m cadbench.model8_train --output runs/refit8.pt
"$py" -m cadbench.corpus8 --jobs 3 > runs/corpus8.json
cmp runs/corpus8.json results/gen8/corpus.json
"$py" -m cadbench.check8 > runs/check8.json
cmp runs/check8.json results/gen8/check.json
"$py" -m cadbench.overlap8 > runs/overlap8.json
cmp runs/overlap8.json results/gen8/overlap.json
"$py" -m cadbench.wording8 --jobs 3 > runs/wording8.json
cmp runs/wording8.json results/gen8/wording8.json
"$py" -m cadbench.bench8 --sources /path/to/seven-files --jobs 6 --output results/gen8 --verify
"$py" -m cadbench.example8 runs/examples8
"$py" scripts/occt-audit.py results/gen8/demo --output runs/audit8.json
"$py" scripts/gen8-report.py runs/results8.html
"$py" -m unittest discover
```

The benchmark commands use the released weights. Training writes a separate checkpoint. The offline report checks the published weight digests and historical score file. Use the filters to inspect individual gains, misses and wrong direct proposals.
