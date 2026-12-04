# Human CAD language in Gen-10

Gen-10 adds a small, optional detector for numbers that express lengths, distances or positions. Its training examples come from historical instructions with real dimensions. On a second project it made too many mistakes to justify letting it change a generated part. The released CAD transformer still uses synthetic request and graph pairs. The private workflow below can train that transformer on reviewed contributions. No volunteer submissions were available for this release.

## Inspect a description

From the [local environment](README.md#run-locally), run

```sh
py=.venv/bin/python
"$py" -m cadbench.human10 inspect "Use 3 copies. Set X to -2 cm and make the pocket 4 mm deep."
```

The result lists candidate numbers, character spans, explicit units, possible millimetre conversions and predicted distance labels. Scores are uncalibrated. A conversion can appear even for a rejected candidate. Only use it after checking the words and label. An unlabelled nonzero value stays unresolved. The scanner accepts signed decimal literals and metric units or spelled-out inches. It leaves ambiguous “in” unresolved. Fractions, scientific notation, packed sizes and identifiers may be missed or split incorrectly. This tool never edits a graph.

## What was measured

The [experiment](results/gen10/human.json) contains 170 historical passages. Three FreeCAD chapters provide 103 training passages with 262 numeric mentions. The product design chapter and 37 passages from CadQuery provide two separate evaluations. No source file or normalized passage crosses this split. Other FormaCAD studies have used some CadQuery passages for different tasks. The split applies to this detector. Authors, repeated constructions and near paraphrases can overlap. This is a curated development comparison. It cannot establish generalization to independent writers.

| Method | FreeCAD numbers correct | CadQuery numbers correct | FreeCAD passages entirely correct | CadQuery passages entirely correct |
|---|---:|---:|---:|---:|
| Treat every number as a distance | 22/43 | 38/70 | 15/30 | 16/37 |
| Require an explicit unit | 43/43 | 51/70 | 30/30 | 30/37 |
| Train on 22 synthetic phrases | 27/43 | 61/70 | 19/30 | 30/37 |
| Train on historical FreeCAD instructions | 40/43 | 45/70 | 27/30 | 23/37 |
| Combine both training sets | 39/43 | 50/70 | 26/30 | 27/37 |

The historical detector missed one distance and marked two unrelated numbers as distances on the product chapter. On CadQuery it missed ten distances and returned fifteen false positives. Explicit units happened to separate every positive and negative in the product chapter. Half the positive CadQuery mentions lacked a recognized explicit unit. The synthetic comparison uses the same fitting procedure with far fewer passages and different vocabulary. These scores cannot isolate a causal effect of human authorship.

A second diagnostic rotates the held-out chapter across all four FreeCAD chapters. It fits a fresh ensemble on the other three each time. The historical detector classified 248 of 305 numbers correctly across these folds. Requiring explicit units gave 241 of 305. Scores vary considerably by chapter. Only the ensemble that excludes product design ships. The auxiliary folds never change it.

### How a label is derived

* The extractor verifies every pinned file hash, removes markup and numbering from selected lines and preserves the remaining wording. An AI assistant selected passages and assigned binary labels in reading order. There has been no independent human label review. A positive means the number denotes geometric size, offset or coordinate, including descriptions of earlier states. Feature counts, angles, directions, software versions and display settings are negatives. The evaluation denominator contains scanner candidates only. A missed token outside that set does not count as an error.
* For 54 selected mentions, the extractor also checks the normalized value against a specific field in a pinned FreeCAD document. The table supplies 35 training links and the brick supplies 19 evaluation links. The detector identified 18 of those 19 as distances. Each mapping was supplied to the audit. The model does not predict these addresses. In the report, C indexes a zero-based sketch constraint, M takes its magnitude when endpoint order affects the sign, and Px, Py and Pz address placement components. The check reads native XML and never executes the source. It checks numeric agreement only. It does not prove every reference, rebuild the whole part or establish a complete request-to-graph pair.
* Each of three independently initialized networks averages into the final score with equal weight. Each has 24,649 parameters. It sees a recognized-unit flag and hashed features from four nearby tokens on either side, with numeric magnitudes masked. One hidden layer of 24 ReLU units predicts a single logit. Full-batch AdamW fits binary cross-entropy for 45 steps at learning rate 0.012 with seeds 31, 83 and 197. A mean sigmoid score of at least 0.5 predicts distance. File paths, native addresses and expected values stay outside the features.

### Sources and reproduction

[The FreeCAD manual](https://github.com/yorikvanhavre/FreeCAD-manual/tree/905578f8aedecc6a7be4d39b0158dda0b96292bb), originally by Yorik van Havre with FreeCAD community contributors, publishes its text and exercise files under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected and cleaned passages, added labels and linked selected values to document fields. Credit the original authors, preserve the license link and indicate changes when sharing adaptations. The [CadQuery 2.1 contributors](https://github.com/CadQuery/cadquery/tree/184a985066284c3895dc58499c0b6bcafaaaa15f) supplied the external documentation and code comments. Observe the [project license](https://github.com/CadQuery/cadquery/blob/184a985066284c3895dc58499c0b6bcafaaaa15f/LICENSE) and file-specific notices. Historical provenance is inferred from the pinned revisions. The distributed report stores numeric annotations, decisions, hashes and source locations. It omits raw passages and upstream CAD files.

```sh
"$py" -m cadbench.human10 verify
"$py" -m cadbench.human10 fit --weights runs/new-detector.pt --output runs/new-report.json
"$py" -m unittest tests.test_human10 tests.test_human9
```

Verification downloads the pinned files, checks their hashes, repeats all fits and checks the released weights and report. For offline reproduction supply both `--manual /path/to/pinned-manual` and `--cadquery /path/to/pinned-cadquery` after either subcommand. Use fresh paths when fitting. See the [file pins](cadbench/human10_sources.json) and [extractor](cadbench/human10.py).

## Train the larger transformer on private requests

Use the [Gen-9 cards, consent form and annotation procedure](HUMAN9.md#collect-descriptions-from-dimensioned-drawings). Keep evaluation writers, layouts and operation orders separate. Preserve difficult evaluation requests even if they cannot be annotated for training. Only train with explicit permission. Check authorship, related designs and consent manually. The importer cannot authenticate a writer or identify every paraphrase.

```sh
"$py" -m cadbench.human10_intake \
  --train runs/private/annotated/*.jsonl --test runs/private/test/*.jsonl
"$py" -m cadbench.human10_intake \
  --train runs/private/annotated/*.jsonl --test runs/private/test/*.jsonl \
  --reviewed --output runs/private/fit10
"$py" -m cadbench.cad_request propose "$prompt" --mode gen10-whole \
  --dimension-weights runs/private/fit10/model10.pt --output runs/private/review
```

Set `$prompt` to a new description. Training still uses the Gen-9 annotation tokenizer, unit conventions and supported graph families. The expanded inference parser can read some constructions outside that training format. Unsupported labels fail validation. The importer checks public training and wording overlaps including Gen-10 measurement cases. It checks evaluation collisions against training inputs under both vocabularies, including shortened Gen-10 inference tokens.

A private fit initializes the larger reader from scratch on the public synthetic corpus plus approved annotations. The comparison runs the released and private standalone Gen-10 readers against the same unseen requests. It checks exact graphs, original and edited geometry, links and writer-averaged success using the [Gen-9 scoring procedure](HUMAN9.md#how-the-private-comparison-is-scored). The automated test uses synthetic fixtures and one training step. No private accuracy estimate is available. Keep requests, derived weights, vocabulary, reviews and small-group reports private.

## Collect independent follow-up wording

The [offline follow-up form](scripts/followup10.html) is a separate, evaluation-only study. It asks for three short instructions after the same successful edit. One target changes a driver without moving the original geometry. Give each willing writer a distinct code such as B01. Ask writers to work independently without examples of the command grammar. The form saves locally. Participation and returning the file are optional.

Keep submissions private. Check permission, authorship, distinct writers and assignment completeness before running the command. The form grants no training or text publication rights. Never feed these files into the training importer.

```sh
"$py" -m cadbench.followup10 --reviewed runs/private/followups/*-followup10.json
```

The scorer resets the same context before each instruction. Applied changes must match the specified named graph exactly. Even algebraically equivalent expressions with different term order can miss this criterion. A change to the current value alone cannot satisfy the midpoint target. The report counts exact edits, wrong edits and other actions separately. It omits codes and text. Keep small samples private when results might identify participants. These are elicited descriptions of three fixed edits. No independent responses were available for this release.
