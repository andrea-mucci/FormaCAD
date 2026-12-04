# FormaCAD Gen-2

Gen-2 turns a dimensioned description into a sequence of editable plate operations, followed by dimension relationships. Open the [example](results/gen2/example/proposal.json) to inspect the program, numeric inputs, bindings, formulas and review questions. The [FreeCAD document](results/gen2/demo/part.FCStd) and [CadQuery program](results/gen2/demo/part.py) preserve the dependencies.

## Try an edit

Follow the [local installation](README.md#run-locally) and [FreeCAD setup](FREECAD.md). Use the repository root and a fresh directory for each export.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'import json; print(json.load(open("results/gen2/example/proposal.json"))["prompt"])')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen2-strict --output runs/proposal
"$py" -m cadbench.cad_request export results/gen2/demo/request.json --output runs/example
"$py" scripts/occt-audit.py runs/example --output runs/example-audit.json
```

Open `runs/proposal/review.html`. Change the first boss height from 12 to 14 mm. The through-hole diameter should grow from 7 to 8 mm, the pocket diameter from 6 to 7 mm and its depth from 9 to 10 mm. Review anchors, units, coefficients and feature order. Save your reviewed request and pass its path to the export command for your own variant. The supplied export example includes five explicit edits. The [OCCT audit](results/gen2/audit.json) checks the resulting solids. These checks do not establish manufacturability or intended fit.

## What the models decide

1. Gen-1 resolves comparative parent descriptions. A normalizer expands common shop terms, diameter symbols, spelling variants and ordered stock dimensions. Specify each dimension explicitly. Keep one operation per clause and put dependencies last.
2. The [operation decoder](OPS2.md) uses four transformer blocks across operations and a recurrent decoder within each operation. It predicts stock, feature kinds, anchors, reflections, parent selectors, argument roles and record boundaries. Numeric measurements are copied. Constrained search combines neural scores with grammar and geometry checks. This covers complete programs within the 15-feature vocabulary. Input segmentation supplies the number of operations. Open-ended sketch synthesis, free-form feature planning and arbitrary CAD code remain outside scope.
3. A 1,116,327-parameter relationship translator continues from Gen-1. Four epochs use 4,800 new sharing examples plus 4,800 replay examples, with 600 validation examples. On 300 separate synthetic sharing instructions, 254 translations matched, 37 were rejected and nine were incorrect. The previous translator can retry rejected links. Accepted mistakes can survive validation.
4. The [multi-source parser](CONSTRAINTS2.md) uses explicit grammar for weighted sums of two to eight inputs, offsets, averages and chained dependencies. The same graph drives the review page, native exports and edits. This capability is deterministic.
5. Select `gen2-strict` to require generated operations. Select `gen2` to compare with the earlier operation parser. If only one succeeds, hybrid uses it. On disagreement it selects the earlier interpretation and exposes the generated alternative. Check the recorded route. Both modes require review. The existing default mode remains available unchanged.

## Measured results

Use **hybrid** for reviewed proposals and **strict** to measure generation. Language improved most on sharing instructions. Strict generation still loses accuracy when operation descriptions become conversational.

| Evaluation | Gen-1 | Strict | Hybrid |
|---|---:|---:|---:|
| Historical designs | 684/696 | 685/696 | 685/696 |
| Earlier language tests | 190/240 | 212/240 | 212/240 |
| Combined unfamiliar wording, included above | 24/48 | 34/48 | 34/48 |
| New sharing instructions | 12/32 | 20/32 | 20/32 |
| New compact operation descriptions | 16/16 | 16/16 | 16/16 |
| Conversational versions of the same designs | 15/16 | 10/16 | 15/16 |
| Single-source formulas | 32/32 | 32/32 | 32/32 |
| Multi-source formulas | 0/24 | 24/24 | 24/24 |
| Invalid requests rejected | 10/10 | 10/10 | 10/10 |
| Published CAD examples | 6/7 | 6/7 | 6/7 |

The [comparison](results/gen2/summary.json) covers 1,042 requests per main parser. The multi-source and published CAD checks are separate. The suites share layouts and include development cases. These rates cannot estimate performance on arbitrary human requests.

* On the 32 new operation prompts, strict returned two incorrect proposals and rejected four. Hybrid selected 27 generated programs and five earlier proposals, solving 31. It still returned one wrong design. Historical hybrid gained one case without losing a previous success. Strict gained two and lost one.
* Removing direct local CNN scores gave 21/32. Using [only local scores](results/gen2/prior.json) with the same constrained search gave 25/32. Combining both gave 26/32. The one-case gain is weak evidence for scaling the decoder. On 160 development designs, combined and local scoring tied.
* All 24 [multi-source predictions](results/gen2/linear.json) matched the intended graph in both Gen-2 modes. Independent geometry checks covered 144 states, including designs that agree initially and diverge after edits.
* The [published CAD comparison](TRANSFER2.md) uses authored prompts for familiar importer fixtures. All parsers matched the six supported designs and both edits per design. All rejected the remaining example requiring exterior fillets.
* A matching solid cannot guarantee intent. Even hybrid returned a wrong historical proposal without a clarification question. Review all outputs.

**Next experiment.** Keep these tests fixed. Collect independently written multi-operation descriptions with explicit span-to-feature annotations, including stock mentioned late, omitted repeated units and ambiguous references. Train segmentation and argument binding jointly. Measure whole-program gains against local scoring, incorrect accepted proposals and clarification quality on new layout families before increasing parameter count.

## Reproduce the evidence

```sh
"$py" scripts/gen2-report.py runs/comparison.html --audit runs/replay.json
"$py" scripts/gen2-data.py runs/data.zip
"$py" -m cadbench.bench2 --verify --output results/gen2 --predict-jobs 4
"$py" -m cadbench.bench2 --full --output runs/comparison --jobs 4 --predict-jobs 4
"$py" -m cadbench.constraints2_eval runs/constraints.json --jobs 4
"$py" -m cadbench.linear2_eval runs/linear.json
```

The offline explorer includes prompts, targets, scores, programs, competing interpretations and rejections. Building it replays every returned strict comparison program without inference. The dataset export checks training split digests and separates evaluation inputs. See the [protocol](BENCH2.md) for reuse, edit mapping and limitations. The linear evaluation checks exact end-to-end requests against the published independently constructed geometry evidence in `results/gen2/constraints.json`. Compare the regenerated constraint evidence separately.

For retraining use a separate checkout. These commands overwrite released checkpoints and metrics. Regenerate evaluations after changing weights. Training used local CPU resources with no cloud charges. See the [operation log](results/gen2/training.json) and [relationship log](results/gen2/links.json) for timings, hashes and selection.

```sh
"$py" -m cadbench.ops2 --threads 5 --epochs 6
"$py" -m cadbench.links2
```
