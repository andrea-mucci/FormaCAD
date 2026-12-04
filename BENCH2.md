# Measuring generated CAD operations

The [benchmark](cadbench/bench2.py) runs the released Gen-1 parser, strict Gen-2 generation and the Gen-2 hybrid on the same requests. The [summary](results/gen2/summary.json) separates the suites. [Individual records](results/gen2/scores.jsonl) contain the original prompt, intended edits, generated program where available, chosen request, review questions and failures.

## Results on the released checkpoints

| Requests passing every required check | Gen-1 | Gen-2 strict | Gen-2 hybrid |
|---|---:|---:|---:|
| Historical designs, 696 | 684 | 685 | 685 |
| Previous language probes, 240 | 190 | 212 | 212 |
| Rewritten dimension links, 32 | 12 | 20 | 20 |
| Affine formulas, 32 | 32 | 32 | 32 |
| Invalid inputs rejected, 10 | 10 | 10 | 10 |
| Compact operation descriptions, 16 | 16 | 16 | 16 |
| Conversational descriptions of the same designs, 16 | 15 | 10 | 15 |

Strict generation gained two historical designs and lost one. Hybrid recovered that loss and retained one gain. A separate Gen-1 geometry run over all 696 historical requests agreed on every nominal and edited pass decision. Gen-1 outcomes also matched the published 282 language, affine and negative decisions.

For the new operation descriptions, strict generation rejected four prompts and returned two incorrect designs. Hybrid selected the earlier parser five times, retaining Gen-1 coverage. The two score controls below passed 21/32 without direct CNN scores and 25/32 with the decoder scores disabled. The full decoder plus CNN passed 26/32, adding only one success over the latter control. This small paired sample provides limited evidence for the incremental value of the decoder. All three Gen-2 operation scoring configurations still use learned features.

Hybrid asked questions on 532/696 historical designs, up from 240 for Gen-1. One historical failure in each mode had no question. Review remains necessary even for a valid solid.

## What each comparison measures

- **Strict** requires a complete generated operation sequence. It still uses the local CNN, including its scores during decoding, grammar constraints, coordinate checks and deterministic geometry validation. Constraints and parent resolution have their own interpretation stages.
- **Hybrid** considers both generated and earlier operations. When two valid interpretations disagree it chooses the earlier operation interpretation and asks for review. The actual source appears in each prediction's route. Link prediction can use the new model, the previous translator or the explicit linear grammar in either mode.
- **Unfused** runs on the new operation pairs only. It removes direct CNN score addition during decoding. The generator still receives CNN embeddings and measurement information.
- **Prior only** runs the same operation pairs with the learned decoder logits weighted to zero. The [separate results](results/gen2/prior.json) retain the CNN scores, constrained search, ranking and checks. Comparing both controls with strict generation helps isolate the contribution of each score source.

Predictions are made from the text before scoring. No reference geometry or target label participates in candidate selection. A proposal that asks a question is scored as returned. No answer or manual repair is supplied. The review count does not estimate human acceptance.

## Three kinds of evidence

**Historical regression.** The 696 earlier designs span 2,236 nominal and edited states. They retain the [original edit mapping](CONTEXT_EVAL.md). Where possible the evaluator reuses a previously verified result within the same case. It checks the historical input manifest, score hashes, request graph and ordered measurement bindings before reuse. All distinct proposals receive fresh checks. Rejections fail. The historical suite has been used throughout development.

**Language and dependency regression.** The 240 earlier language requests, 10 invalid requests and 32 affine requests repeat the [Gen-1 tests](GEN_EVAL.md). The new [link phrases](results/gen2/link-phrases.json) add 32 combinations on the same original layouts with two rewritten link instructions per request. Their author provided opaque phrase hashes for exclusion from new training. Related vocabulary and syntax can overlap. Valid language and affine tasks require the intended parameter graph and every edited shape. The affine references use independent arithmetic. The negative suite counts rejections as passes and has no reference solid. A rejection alone does not establish that the explanation was correct.

**Independent operation descriptions.** A separate AI author wrote the [32 prompts](cadbench/bench2_cases.py) before inspecting Gen-2 model code or predictions. The author knew the prior grammar and operation inventory. Sixteen hand-specified layouts each have compact and conversational descriptions, with the stock described last in five prose requests. They cover all 15 supported feature kinds, between two and five feature groups per design, edge anchors, reflections, parent references and rotated holes. Each pair shares the same solid and edits. Measurements move with their source bindings when wording changes. An independent workplane construction checks the target at the original values and after changing plate width, one dimension per operation and the final X coordinate, each from nominal. Every edit must change the reference solid. Predictions are tested by transferring each edit to the corresponding input measurement. A geometrically equivalent graph can pass. Pair success requires both descriptions to pass.

These are synthetic or AI-authored tasks with deliberately repeated layouts. They do not support an aggregate human-language accuracy claim. The construction paths share the OCCT kernel. Native round trips and the separate multi-source constraint checks are outside this comparison.

## Replay

From the project root, use a fresh output directory for a new run.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m cadbench.bench2 --output results/gen2 --verify --predict-jobs 4
.venv/bin/python -m cadbench.bench2 --output runs/new-comparison --jobs 4 --predict-jobs 4
.venv/bin/python -m cadbench.prior2_eval runs/new-comparison/prior.json --jobs 2
```

Replay hashes the input cases, weights and stored scores, regenerates all parser decisions and recomputes totals. Floating confidence fields can vary slightly across CPUs and are ignored for decision comparison. Geometry runs can resume completed cases from a partial file if their inputs and predictions are unchanged. Add `--full` to rebuild historical geometry too. Identical proposals within a case share checks. Matching a verified reference graph and its edit bindings also shares its solid checks. Timings include process startup and checkpoint loading and exclude geometry.

The pass count always uses every request in its group. Nominal counts check the initial shape. For exact-link tasks a nominal match may still fail because the request graph differs. Historical specialist scores may have no exact-graph metric. Use the geometry pass count for that suite. Gains and losses compare against Gen-1 on the same cases. The wrong-without-question count flags returned failures without a review question.
