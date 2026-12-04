# From text to an editable part with explicit placement

See the [newer release](FEATURES.md) for neural machining, edge-relative placement and the current default models. This page describes the earlier implementation.

4 December 2026

The project now reads **signed X and Y positions from a written request**. It can place round holes and horizontal or vertical round-ended slots on a rectangular plate. The user supplies the desired coordinates. Automatic selection of optimal locations, relative offsets and mechanical suitability remain outside this model.

The command below selects between two specialized neural parsers. One predicts explicit placement. The other learns feature types, dimension assignments and shared diameters for the previous plate and disk grammar. Both start from random weights. A small set of routing rules chooses the parser. This is a modular prototype toward the proposed larger language model. It uses no external AI service.

## Open the examples

* [Predicted placement in FreeCAD](results/position/demo/part.FCStd) has a hole at (−28, 12) mm and a horizontal slot at (25, −10) mm. Change **Dimensions → Param_f1_x** to −20 mm. Compare with the [shifted hole](results/position/demo/edit-0.step). The slot stays fixed.
* [Predicted linked dimensions](results/binding/demo/part.FCStd) has a raised center boss and four holes. Change **Dimensions → Param_p3** from 5.1 to 5.45 mm. All five diameters change together. The previous parser proposed four raised studs for this request. The new [proposal](results/binding/demo/proposal.json) records both interpretations.
* [Machining example](results/machining/part.FCStd) includes editable counterbores and countersinks. The [machining compiler](MACHINING.md) currently accepts structured dimensions. Neural prediction of these operations is still pending.

## Run a request

Use the [project setup](README.md) and [FreeCAD configuration](FREECAD.md). The project ZIP includes the trained weights. Start in its extracted directory and choose fresh output folders.

```sh
make setup
make doctor
prompt='Plate width 120 mm, depth 80 mm, thickness 8 mm. Hole diameter 9 mm, X -28 mm, Y +12 mm. Horizontal slot length 24 mm, width 7 mm, X +25 mm, Y -10 mm.'
.venv/bin/python -m cadbench.cad_request propose "$prompt" --output runs/proposal
```

Open **runs/proposal/review.html** locally. Check the sign and axis of every coordinate, slot orientation, unit conversion and feature size. The placement page lets you edit dimensions and slot direction in a top view. Download the reviewed JSON and put it in the project directory. The optional edit below uses millimetres and makes a second STEP state.

```sh
.venv/bin/python -m cadbench.cad_request export reviewed-placement.json \
  --edit f1_x=-20 --output runs/my-plate
```

For the fixed layout, write one sentence per feature group. Use a decimal measurement with units for every independent value. Express shared dimensions by referring to their owner. The [correction editor](REVIEW.md) lets you change feature types and reassign, split or link dimension slots. Review the drawing, download reviewed.json and put it in the project directory.

```sh
prompt='Use a rectangular plate with depth 110.7 mm, width 84.3 mm and thickness 22.6 mm. Add a centered round boss with diameter 5.1 mm and height 2.7 mm. At all four combinations of quarter width and quarter depth offsets, drill through holes with the same diameter as the center feature.'
.venv/bin/python -m cadbench.cad_request propose "$prompt" --output runs/linked
.venv/bin/python -m cadbench.cad_request export reviewed.json \
  --edit 'Set @3 to 5.45 mm' --output runs/my-linked-plate
```

Verify slot numbers again after editing. The reviewed export uses your supplied interpretation and validates the resulting geometry. A browser drawing is schematic. Neither the preview nor a passing CAD check establishes intent, mechanical performance or printability.

Use `--mode position` or `--mode binding` with **propose** to override routing. The automatic rules look for slot terms, signed dimensions and coordinate language. They were adjusted during development, including a fix for quarter-span descriptions. Mixed requests can be misrouted. The two schemas cannot yet combine arbitrary placement with every fixed-layout feature. The [placement model guide](POSITION.md) describes the lower-level CLI, independent dimensions and geometry limits.

## Measured performance

Each success requires the intended solid before and after one specified change. Every unfamiliar wording, failed build or wrong edit remains in the denominator. The two benchmark families use different prompts and should be reported separately.

### Explicit coordinates

| Synthetic test | Matched both states | Proposals that compiled |
|---|---:|---:|
| Withheld field orders | 60/60 | 60/60 |
| Withheld wording | 12/60 | 41/60 |

A 14,635-parameter bidirectional GRU learns operation and measurement roles. It trained on 2,400 labelled clauses. The deterministic compiler applies the numbers to the predicted roles and builds constrained sketch geometry. Only 28 of the 60 reordered cases and none of the unfamiliar wording cases passed without warnings. All 28 warning-free interpretations matched. The model still needs better language coverage. See [placement scores](results/position/summary.json).

### Feature and dimension assignment

| Diagnostic set | Previous parser | New system | Used new clause parser |
|---|---:|---:|---:|
| New dimensions | 224/224 | 224/224 | 224 |
| Unseen operation combinations | 432/432 | 432/432 | 432 |
| Alternate wording | 90/224 | 224/224 | 224 |
| Earlier hand-written requests | 12/24 | 13/24 | 9 |
| Separate AI author from the previous milestone | 19/40 | 21/40 | 10 |
| Shared references within that 40 | 2/11 | 2/11 | 0 |

All these sets were known during development. The 224 alternate descriptions follow a regular sentence structure. Their result shows the benefit of local assignments on that structure. It cannot establish general language performance. The remaining 30 requests in the 40-case set used the previous whole-prompt parser. All 11 shared-reference cases there required fallback. One of 16 unsupported requests produced agreement between both parsers. **Always review the result, even when the models agree.** No unattended acceptance rate is claimed for this workflow.

The [clause model](cadbench/binding.py) uses two convolutions and three supervised outputs. Each sentence gets a feature label, each measurement gets a role and a shared diameter gets an owner. The decoder assigns each required role once, resolves links in construction order and checks the graph. When local construction fails, it presents the previous model’s candidate for correction. Agreement and local scores are diagnostic. They are not probabilities of correct intent.

The training labels come from the same reviewed parents and paraphrases as the [previous experiment](LANGUAGE.md). The label builder verifies that reassembling every clause reproduces its source recipe, including transitive references. It uses generator conventions only while deriving labels. A 19,301-parameter network trained on 25,760 fitting clauses and selected epoch 14 on 1,800 validation clauses. See the [training record](results/binding/model.json), [paired results](results/binding/summary.json) and [individual decisions](results/binding/scores.jsonl).

The evaluator reuses verified comparisons for identical prior predictions and identical checked targets. It constructs and compares both states for other recipes. The explicit placement benchmark builds its own references. Native save, reopen and STEP checks were run on the demonstrations. The full language benchmark does not reopen every predicted alternative in FreeCAD.

## OCCT3D decision

Keep the open-source Open CASCADE Technology kernel and its direct Python bindings in the project. [OCCT3D](https://occt3d.com/) also offers commercial SDKs and engineering services. Defer those until a concrete exchange format, integration or support requirement justifies the cost. No additional paid software was installed.

The [direct audit](OCCT.md) reads STEP through OCP, checks validity, topology, bounds, volume and recorded file hashes. The first 13 demo states passed. The [five additional neural demo states](results/occt/neural.json) also passed. The direct path can detect transfer and bookkeeping discrepancies. FreeCAD and CadQuery share the OCCT kernel family, so correlated errors remain possible. Keep independent construction methods, analytical checks and shape comparisons.

## Human evaluation is pending

No verified human responses were available. The **human-study.html** form supplies 12 drawings from distinct held-out combinations, six with shared references. It omits model proposals and source wording. These are new descriptions of existing targets. Ask several people to write independently using pseudonymous author codes. Keep the models fixed and use only responses submitted with consent for local evaluation. No responses are sent automatically.

```sh
.venv/bin/python -m cadbench.author_study descriptions-*.jsonl --output runs/human-study
```

The scorer maps each distinct supplied value back to the reference, including the edit. It reports both systems per author and overall, keeps unscorable submissions as misses and records unanswered tasks separately. Authorship is self-attested. Review the descriptions for ambiguity and report only aggregates. Each participant sees the required measurements and placement conventions, so this measures guided description ability. A separate unconstrained user study would be needed for broader claims.

## Reproduce and extend

Both new networks trained locally on CPU in about 52 seconds of combined reported training runs. That excludes CAD verification and packaging. Cloud and paid API spend was **$0**. Local hardware and electricity are excluded. These are single runs of small specialized networks.

```sh
make test
.venv/bin/python scripts/replay-binding.py
.venv/bin/python -m cadbench.position_eval --replay
.venv/bin/python scripts/occt-audit.py results/binding/demo results/position/demo
# From a fresh run directory, regenerate the fitting descriptions and train
make language-data
.venv/bin/python -m cadbench.binding train
.venv/bin/python -m cadbench.binding_eval --checkpoint runs/binding/model.pt --jobs 3
.venv/bin/python -m cadbench.position_data --output runs/new-position
.venv/bin/python -m cadbench.position_eval --run runs/new-position --jobs 2
```

Replay checks saved predictions. Full evaluation reruns geometry comparisons where required. The clause fallback and baseline comparison need the distributed language checkpoint. Training artifacts are excluded from Git by default and the downloadable project includes the necessary checkpoints.

The next priority is to learn links across sentence boundaries and relative placement instructions. Use the separate human descriptions to measure the current system first. Reserve new authors for later testing if their feedback informs design changes.
