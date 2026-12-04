# Gen-13 language reader

The reader turns descriptions of plates with four to eight holes, windows, circular pockets or bosses into editable graphs. Each linked field copies or negates the same field on an earlier feature. Operation generation for other shapes, clarification, repair and selection among readers are evaluated separately. These results measure a single reader.

## What changed

The scanner normalizes common wording before attention. It strips selected connecting words, distinguishes stock width from feature diameter in “across”, and recognizes front-to-back depth. Inline links share a cue while deferred instructions retain the delimiter between owner and source. The scanner keeps original offsets and rejects a change in the unit attached to any number. Unknown words remain available as unknown tokens. The scanner rules were developed with access to earlier diagnostic prompts.

A fresh 280,396-parameter network uses the existing width-96 encoder, two convolutional layers, two four-head transformer layers and separate predictions for field, sign, owner and source. Owner and source attention point at operation anchors. Constrained decoding binds explicit labels and references, assigns the required slots, checks evidence against the text and lowers the graph. Replay reconstructs the named graph from the trace. This hybrid still has a finite vocabulary and can miss intent. Review the evidence before using a prediction.

The public fit uses the same 4,096 **synthetic** examples, seed 1202 and optimizer schedule as the diverse Gen-12 control. No human examples were added to these weights. Six epochs on the local GTX 1660 Ti used AdamW, batches of 32, 2.5% token masking and cosine decay from 0.00085 to 0.0003. Final mean batch loss was 0.065986. The optional Python training argument `extra` accepts already approved, split-safe annotations and checks replay. Provenance, permission and evaluation isolation must be established upstream.

## Evaluation

[Machine-readable report](results/gen13/language.json) records hashes, target graphs for the new trials, edits, per-case outcomes and indexed references to [prior cases](results/gen12/diverse.json). Every training annotation is replayed with original spans. Each graph is compared to its counterpart in the previously audited Gen-12 corpus. The nominal training geometry result is reused after verifying the corpus digest and all 4,096 graph matches.

The earlier suites are development diagnostics. The new paired challenge was written after freezing weights and inference. It samples twelve layouts at each length from four through eight. Every operation order is absent from training. Short orders can repeat across different graphs. Each target has two descriptions. Both its original solid and an edited solid are compared with independent reference builds in OCCT. Only exact, replayable graphs inherit those checks. The two descriptions must also have distinct encoded Gen-13 input sequences absent from training and the earlier diagnostics. These are generated templates from the same layout generator. They provide no estimate of accuracy on independent human requests.

Mean training length fell from 138.6 to 79.3 tokens. The paired challenge covers 54 distinct unseen operation orders. The table counts exact graphs for valid descriptions. Remaining Gen-13 cases were refusals. The diverse Gen-12 reader also accepted three incorrect graphs in the reordered trial.

| Reader-only suite | Cases | Gen-12 large | Gen-12 diverse | Gen-13 | Gen-13 without decoder pins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier familiar | 120 | 120 | 120 | 120 | 101 |
| Earlier rewritten | 120 | 0 | 116 | 120 | 120 |
| Earlier “fresh” | 60 | 0 | 0 | 60 | 60 |
| Earlier free descriptions | 19 | 2 | 2 | 2 | 2 |
| New prefix wording | 60 | 8 | 1 | 59 | 59 |
| Same new graphs with reordered stock and mixed labels | 60 | 0 | 2 | 0 | 0 |

All four settings refused the 60 older missing-thickness cases and the 60 new controls. The latter remove a width, duplicate a depth label, negate a feature or supply conflicting units. Disabling decoder pins retains normalization, assignment, compilation and evidence checks. The comparison with diverse Gen-12 changes preprocessing and consistency checks together. Neither trial isolates a change in attention architecture.

The sharp drop on reordered descriptions merits a targeted follow-up. Randomize stock field order and train with labels on either side of a value. Test each change independently on fresh graphs. This challenge varies both at once and cannot establish which caused a particular refusal.

A [separate set of assistant-written probes](results/gen13/language_free.json) pairs four concise engineering notes with conversational restatements of the same targets. Gen-13 and the diverse Gen-12 control both recovered all four notes and refused all four conversational requests. This small check exposes a gap in handling pronouns, grouped relationships and dimensions distributed across sentences. A practical next experiment is to collect independently written paired descriptions, split by contributor and graph, and test recovery of the same dependencies under changes in wording.

## Combined parsers

The [matched comparison](results/gen13/language_combined.json) runs both complete parsers on the same 188 prompts. Each direct prediction needs an exact named graph and passing nominal and edited OCCT rebuilds. Both parsers refused all 60 invalid controls. Every other unsuccessful case was also a refusal. Neither parser asked a question or returned an incorrect direct result on this set.

| Valid prompts | Count | Gen-12 verified | Gen-13 verified |
| --- | ---: | ---: | ---: |
| New prefix wording | 60 | 8 | 59 |
| Reordered wording | 60 | 0 | 0 |
| Engineering notes | 4 | 3 | 4 |
| Conversational restatements | 4 | 0 | 0 |
| Total | 128 | 11 | 63 |

Of the 63 verified Gen-13 outputs, 52 used the new reader, ten used the older reader and one used the draft parser. The combined benchmark reads the two published case files from the results directory. It records their hashes, the two routing module hashes, checkpoint hashes and individual outcomes.

## Reproduction

Run in the repository environment with its pinned dependencies. The shipped weights suffice for evaluation. The report compares the pinned diverse and large Gen-12 checkpoints. The optional raw training command reproduces the matched baseline in a scratch location. Hardware and library differences can change learned weights.

```sh
mkdir -p runs/lang13
python -m cadbench.scaling13 --jobs 2 > runs/lang13/language.json
python -m cadbench.scaling13_free > runs/lang13/language_free.json
python -m cadbench.scaling13_combined --jobs 2 > runs/lang13/language_combined.json
python -m unittest tests.test_model13
python -m cadbench.model13_train --device cuda --output runs/lang13/normalized.pt
python -m cadbench.model13_train --device cuda --raw --output runs/lang13/raw.pt
```

Pass a scratch normalized checkpoint as the second argument of `model13.predict` for individual comparisons. The raw control uses `model12.predict`. CPU training is also supported.
