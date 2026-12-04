# Reading dimensions in different orders

A phrase such as “8 mm for Y” can sit next to another measurement. Gen-13 removed “for” and could treat Y as the label of the next number. Gen-14 distinguishes a trailing label from a leading one. A second failure came from the unknown-token embedding. During training, random token masking sometimes hides entire operation nouns. In early tests a pair of unfamiliar words before a boss could trigger a spurious extra operation. Ordinary context now has its own learned embedding, separate from that training mask.

## Model and data

The [scanner](cadbench/model14.py) preserves the source positions of numbers, units, references and labels. It identifies postfix adjectives and looks back into the original text for “for” between a measurement and a field name. It checks that unit assignments survive normalization. Words outside the structural vocabulary share a context token. This generalizes across some unfamiliar connecting phrases but can hide meaningful distinctions. Unsupported intent filters are incomplete. Always inspect dimensions and live references.

The network starts from random weights. It retains the width-96 architecture with two local convolutions, two four-head transformer layers, field and sign classifiers, and attention pointers for owner and reference source. Its slot assignment enforces a complete design. Constrained decoding pins some explicit labels, owners and references. Both decoder settings check the original evidence. Training on permutations encourages robustness without guaranteeing invariance.

The [generator](cadbench/model14_train.py) reuses 4,096 previously checked graph targets. It replaces half of their descriptions with independently shuffled stock and feature fields, mixes leading and trailing labels, and varies reference wording. Each annotation must reproduce the original graph and text spans. No new participant wording entered these public weights. The reader covers four to eight holes, rectangular windows, circular pockets and bosses. Advanced operations use separate paths.

Both new fits use seed 1402, six epochs, batches of 32 and AdamW with cosine decay from 0.00085 to 0.0003. The comparison checkpoint uses the same shuffled descriptions with the Gen-13 scanner and decoder. Differences include vocabulary and evidence checks. A single seed cannot establish a scaling trend. Both fits ran locally on the GTX 1660 Ti. The released reader has 280,588 parameters. Its training command took 70 seconds, including data generation. The comparison fit took 67 seconds. The jobs overlapped and shared the device, so these are approximate elapsed times.

## Evaluation

[Frozen prompts](results/gen14/language_inputs.json) · [Per-case predictions and audit](results/gen14/language.json)

The 188 earlier Gen-13 prompts informed development. On the prior reordered descriptions, the standalone reader recovered **60/60**, versus **0/60** before. On the corresponding prefix descriptions it fell from **59/60 to 48/60**. This is one reason the combined pipeline keeps older readers available. Both readers refused all 60 malformed controls. Neither handled the four prior conversational rewrites.

The new comparison was constructed after freezing the fit and inference code. It uses 30 synthetic layouts, six at each feature count. Their distinct operation orders do not occur in training. Six four-feature orders also occurred in the previous challenge, with different dimensions or links. The generator checks graph identities and, for valid inputs, encoded token sequences against training. Each layout contributes eight prompts.

* Six permutations vary only the sequence of the three labelled stock dimensions. Feature wording stays identical within each layout. The letters W, D and T denote width, depth and thickness. Across layouts, labels precede values, follow them as adjectives, or follow “for the”.
* One prose rewrite changes the header, feature wording and field order together. It includes possessives and language such as “following feature 1”. This harder arm measures transfer beyond stock order. Its differences cannot be attributed to one cause.
* One control omits width, duplicates depth or attaches conflicting units. Correct behavior is refusal.

The [evaluator](cadbench/scaling14.py) verifies every training annotation and checks the target identities against the existing 4,096-graph geometry audit. It checks each new reference before and after a simultaneous parameter edit against an independent construction. A prediction must reproduce the exact named target and replay from its trace to inherit that geometry result. This standalone measure excludes earlier readers, explicit plate parsing and geometry-based candidate selection.

| Standalone reader | Exact permutations / 180 | Layouts exact in every order / 30 | Prose exact / 30 | Invalid controls refused / 30 |
|---|---:|---:|---:|---:|
| Gen-13 | 0 | 0 | 0 | 30 |
| Shuffled fit with Gen-13 scanner and decoder | 24 | 4 | 0 | 30 |
| Gen-14 | 180 | 30 | 0 | 30 |
| Gen-14 without decoder pins | 180 | 30 | 0 | 30 |

All other valid prompts were refused. There were no incorrect direct predictions on these suites. Six permutations of one layout are correlated observations. Even the Gen-13 reference refused every canonical-order prompt here, so the improvement cannot be attributed solely to order. The new descriptions also differ in surrounding language. Shuffling alone produced modest gains. Distinguishing postfix labels and ordinary context improved coverage substantially in the matched fit. Removing decoder pins left these results unchanged, although assignment and evidence checks still constrain both settings.

### Why the prose cases still failed

The scanner interprets the introductory “First” in “First I'd like” as an ordinal reference. It also maps “following” to the ordinary context token, whereas “matching” identifies a link. A [post-hoc diagnostic](results/gen14/language_prose.json) changes the input while leaving weights and targets fixed. Removing “First” alone recovered 1/30. Replacing “following feature” with “matching feature” alone recovered none. Applying both substitutions recovered 28/30, with the remaining two refused.

This diagnostic was designed after seeing the failures. The published reader does not perform those substitutions. The next experiment should distinguish discourse markers from real ordinal references and test alternate link verbs on independently collected language. Globally dropping “first” would destroy valid references.

## Reproduce

Use the [local environment](README.md#run-locally). The released checkpoints include the matched comparison. Refits can vary by device and software version. Generate new weights in a scratch directory to keep the published evidence intact.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs/lang14
"$py" -m cadbench.model14_train --device cpu --output runs/lang14/model14.pt
"$py" -m cadbench.model14_train --device cpu --legacy-scan --output runs/lang14/model14_legacy.pt
"$py" -m cadbench.scaling14 --inputs > runs/lang14/inputs.json
cmp runs/lang14/inputs.json results/gen14/language_inputs.json
"$py" -m cadbench.scaling14 --jobs 2 > runs/lang14/report.json
cmp runs/lang14/report.json results/gen14/language.json
"$py" -m cadbench.scaling14_prose > runs/lang14/prose.json
cmp runs/lang14/prose.json results/gen14/language_prose.json
"$py" -m unittest tests.test_model14
```

For CUDA training use the [isolated GPU setup](MODEL12.md#reproduce) and pass `--device cuda`.
