# CAD language experiment 2

4 December 2026

The second parser matched **19 of 40 fresh descriptions**, up from **6 of 40** with the original weights. It retained every match on the familiar generated dimension and combination tests. **Use it with manual review.** Its clarification policy withheld most fresh requests and still accepted many errors on alternate wording.

The project ZIP includes both trained checkpoints and an offline **language-results.html** explorer. Filter by sample and decision to inspect wrong answers and requests for clarification. The [original experiment](HYBRID.md) remains frozen. The separate [placement extension](PLACEMENT.md) adds editable coordinates and rounded slots through structured input.

## Results

A raw match requires the intended solid before and after the specified parameter edit. It counts all supported requests, including those the policy holds for clarification. Accepted counts show how often the software would allow a request to proceed to export checks. Wrong accepts count the mistakes among those decisions. A policy that withholds every answer has no measurable accuracy among accepted answers.

| Sample | Requests | Original | New | Retrieval | Accepted | Wrong accepts |
|---|---:|---:|---:|---:|---:|---:|
| Fresh supported descriptions | 40 | 6 (15.0%) | 19 (47.5%) | 5 (12.5%) | 2 | 0 |
| Needs clarification or outside scope | 16 | — | — | — | 0 | 0 |
| Earlier hand-written descriptions | 24 | 2 (8.3%) | 12 (50.0%) | 5 (20.8%) | 1 | 0 |
| Alternate wording | 224 | 18 (8.0%) | 90 (40.2%) | 25 (11.2%) | 66 | 34 |
| Unseen combinations | 432 | 432 (100.0%) | 432 (100.0%) | 0 (0.0%) | 414 | 0 |
| New dimensions | 224 | 224 (100.0%) | 224 (100.0%) | 190 (84.8%) | 217 | 0 |

**Fresh language.** None of the 40 normalized descriptions occurred in training. The new model fixed 15 earlier misses and lost two earlier successes. It chose the right sequence of operations in 29 cases. Ten of those still assigned dimensions incorrectly. Only 2 of 11 designs with shared references matched. On the six fresh examples from unseen operation families, five matched. These small subsets are diagnostic.

**Clarification tradeoff.** Both accepted fresh requests matched, but the policy covered only 5% of supported requests. It withheld all 16 unsupported requests. Unfamiliar words appeared in 38 of 40 supported descriptions. Using the numerical score alone would have accepted 12 supported requests with five errors and seven unsupported requests. Replacing every withheld prediction with retrieval would reduce raw matches from 19 to seven. Neither shortcut is suitable for automatic export.

**High scores can be wrong.** Only 32 of the 66 accepted alternate phrasings matched. Five incorrect accepts had scores at or above 0.99. In p00772 the model exchanged post heights. In p00845 it added four studs where the request specified through holes. The software now spells out the proposed feature types and locations during review. A successful CAD export demonstrates consistency with that interpretation. Always check it against the request.

The [per-request results](results/language/scores.jsonl) include original text, reference recipes, proposed operations, decisions, explanations and comparisons. The [summary](results/language/summary.json) includes shared-reference and unseen-family subsets, a score-only diagnostic and a fallback that copies the nearest training recipe whenever the policy declines. Retrieval uses normalized words and adjacent word pairs, matches the measurement count and binds the supplied values. It is an evaluation baseline. The exporter never substitutes a retrieved part.

## What changed

* The second network starts with random weights and uses the same [operation and dimension pointer architecture](HYBRID_MODEL.md). No pretrained model, external CAD files or paid service entered training. The larger vocabulary changes the embedding count. The model still handles a limited [geometry grammar](HYBRID_GEOMETRY.md) with prescribed quarter-span placement.
* Each of the 1,568 original fitting designs received four new descriptions. The 7,840 fitting rows contain 7,376 distinct normalized texts. In 5,688 rows the measurement order changes. The [generator](LANGUAGE_DATA.md) varies clause order, vocabulary, units and references to other features. It reverses each slot permutation to check the recipe and requested edit against the verified parent. This adds language diversity while keeping the number of independent fitting shapes fixed.
* The 12 original validation families were divided into two groups of six. One group supplies 540 rows for checkpoint selection. The other supplies 540 disjoint rows for setting the decision threshold. Neither updates the weights. The [manifest](results/language/manifest.json) records hashes and the family partition. The use of these locally authored examples is limited to this experiment.
* The earlier wording and hand-written sets were visible during development. Treat those results as diagnostics. The old dimension split includes 105 normalized prompts already in fitting. The unseen-combination split still uses the generator’s familiar phrasing. Changes to data volume, vocabulary, optimization duration and validation composition mean this comparison measures the whole revised system.
* A separate AI author supplied a [frozen evaluation set](results/language/BLIND.md) of 40 supported requests and 16 incomplete, conflicting, impossible or unsupported requests. The author knew the grammar and some previous examples, and did not inspect the new training descriptions or predictions during authorship. The test has no independent human review. Its small, deliberately challenging sample cannot establish performance on user traffic.

The [training record](results/language/model.json) contains the losses, hashes and settings. The 116,430-parameter model trained for 24 epochs from seed 73 on four local CPU threads. Validation selected epoch 24 with 524 of 540 exact recipes. Training and validation took 306.5 seconds. This is one run. No GPU, rented compute or paid API was used. External spend was **$0**, excluding local electricity and hardware.

The final clean checkout passed all 178 tests. The extracted project archive reproduced both networks’ predictions and the second model’s decisions on all 960 evaluation requests. It also regenerated the training manifest and editable demo.

## When the software asks for clarification

The decoder chooses a legal combination of operations and dimension references. Its decision score is the weakest softmax value among the thirteen chosen labels, including unused positions. This score is a ranking signal. It has no interpretation as the probability that a design is correct.

The [policy](results/language/policy.json) searches a fixed threshold grid on calibration data. It chooses the lowest threshold retaining at least 40 requests with at least 98% exact recipes after the other checks. If none qualifies, all requests require review. Parsing failure, unknown words, selected unsupported terms and failed geometry guards also prevent automatic export. A low score prompts a question about the weakest operation or dimension. Unknown words can include harmless phrasing. Familiar words can still express unsupported intent.

The selected threshold was 0.50. On 540 calibration examples, 527 passed and 517 of those had the exact recipe (98.1%). This is an empirical selection target on related synthetic prompts. It provides no accuracy guarantee on new language.

A refusal on an unsupported case counts as withholding export. The benchmark does not establish that the question resolves the ambiguity. This is a single-turn review workflow. Supply a revised prompt or inspect and correct the proposed recipe. Review every accepted interpretation as well.

## Geometry and editing

The 40 new targets passed 80 checks across the original and edited states. Each was built with CadQuery, checked against an independent profile construction, saved as editable FreeCAD geometry, reopened, recomputed and transferred through STEP. See the [native results](results/language/native.json). Earlier targets retain their previously recorded evidence. When a prediction exactly matches the verified recipe, dimensions and edit, the evaluator reuses that proof after checking the graph digest and edit. For a different prediction it attempts both builds and compares the solids to the reference construction. A failure stays in the denominator. All paths share OCCT. These checks cover one edit per target and exclude physical printability.

For coordinates outside the neural grammar, open the [editable slot example](results/placement/part.FCStd). Change **Dimensions → Param_offset_x** from 34 to 29 mm and recompute. Four slots move inward while the off-center hole stays fixed. A fully constrained line-and-arc sketch drives the extrusion. The [structured compiler](PLACEMENT.md) supports individually placed round holes and horizontal or vertical slots with linked parameters. All five example states passed. Learning these placements from language remains future work.

## Run the released model

Use the Linux CPU [setup](README.md) and [FreeCAD configuration](FREECAD.md). Run commands in the extracted project directory. The ZIP includes the two weights under `weights`. A source-only Git checkout needs the weights from the ZIP for exact replay.

Open the [model-generated FreeCAD example](results/language/demo/part.FCStd). This is p01493 from the wording diagnostic, selected to illustrate a successful correction. The request gives depth before width, and links the post diameters to the center hole. Change **Dimensions → Param_p3** from 6.5 to 6.85 mm. Compare the [edited STEP](results/language/demo/edit-0.step). The earlier model missed this recipe. Both states of the new export were checked against the intended design.

```sh
make setup
make doctor
prompt='Use a rectangular plate with depth 100.0 mm, width 72.8 mm and thickness 1.2 cm. Drill a centered through hole with diameter 6.5 mm. At plus and minus a quarter of the depth on the y axis, add round posts with the same diameter as the center feature and height 3.6 mm.'
.venv/bin/python -m cadbench.language predict "$prompt" --edit 'Set @3 to 6.85 mm' --output runs/my-plate
```

Use explicit positive decimal lengths with mm, cm or inches on every measurement. Omit `--output` to preview. Exit status 2 can mean clarification or an input error. Read the message. A declined prompt produces no CAD export. To review a proposal in machine-readable form, run the following separately.

```sh
.venv/bin/python -m cadbench.language predict "$prompt" --json > proposal.json
```

Inspect the proposed tokens and values against the [grammar](HYBRID_GEOMETRY.md). If parsing failed, restate the request. Otherwise correct any mistakes and save the confirmed recipe as reviewed.json. The explicit recipe path below relies on your confirmation of intent and performs geometry checks. It bypasses the automatic language decision.

```sh
.venv/bin/python -m cadbench.hybrid --recipe reviewed.json --output runs/reviewed
.venv/bin/python scripts/language-release.py
```

The last command replays both networks, checks decisions against saved records and verifies summary counts. It does not rebuild geometry. For full regeneration use unused run directories.

```sh
make language-data
make language-train
make language-references JOBS=3
make language-evaluate JOBS=5
.venv/bin/python scripts/language-report.py --results runs/language runs/new-results.html
.venv/bin/python scripts/language-release.py --package runs/language-data.zip
make test
```

The fresh checkpoint and policy live under `runs/language`. To try those, add `--checkpoint runs/language/model/model.pt --policy runs/language/policy.json` to the prediction command. The separate data ZIP contains fitting, validation and calibration descriptions, the reserved test and its 40 reference CAD folders. Keep all variants of a source together. The earlier full CAD collection is distributed separately.

## Next decision

Keep the current weights and author test fixed. Prioritize explicit supervision for each feature, its dimensions and its links to other features. Include closely matched pairs that differ in just one instruction, such as a hole versus a raised post or linked versus independently editable diameters. Test a confirmation step that highlights the exact phrase supporting each assignment and lets the user correct it.

Next, collect descriptions from several human designers, hold out whole authors and reserve a new test before fitting. Measure raw paired accuracy, coverage, incorrect accepts and whether clarification actually fixes the design. Compare policies at the same coverage. Only then decide whether a larger network or learned X/Y placement justifies more compute.
