# FormaCAD Gen-1

Gen-1 translates short English instructions into editable CAD relationships. For example, “Make feature 4 diameter half the diameter of feature 2” can become a persistent scale factor of 0.5. Editing the driving diameter then changes both features. The [interactive example](results/gen/example/review.html), [FreeCAD part](results/gen/demo/part.FCStd) and [CadQuery program](results/gen/demo/part.py) show a verified design. Download the HTML file and open it locally.

In the example, increase plate thickness from 10 to 12 mm. The through-hole grows from 6 to 8 mm. The pocket diameter follows half the through-hole diameter plus 3 mm, so it grows from 6 to 7 mm. The pocket depth independently follows half the supporting boss height. Both project-generated native formats retained these relationships after reimport.

## Measured results

**The released parser solves 684/696 historical designs (98.3%).** This ties the existing routing control. The first run below exposed five unnecessary rejections. The phrase extractor sometimes interpreted a new boss as an attachment or translated an already explicit comparison followed by “boss top”. After fixing those boundaries, the [follow-up run](results/gen/followup.json) recovered all five with unchanged weights. Two other proposals kept passing with simpler traces. All language and rejection scores stayed unchanged. This correction used the historical errors, so the table preserves the original comparison.

| Evaluation | Earlier learned pointer | Earlier ranking | Earlier wording rules | Frozen Gen-1 pipeline |
| --- | ---: | ---: | ---: | ---: |
| Historical geometry | 676/696 | 681/696 | — | 679/696 |
| Earlier independent wording | 2/32 | 2/32 | 10/32 | 32/32 |
| Fresh comparison wording | 2/48 | 2/48 | 4/48 | 46/48 |
| Fresh dimension wording | 0/48 | 0/48 | 0/48 | 24/48 |
| Both wording changes | 0/48 | 0/48 | 0/48 | 24/48 |

The historical suite contains 2,236 nominal and edited states. The same routing policy without the generator solved 684/696. The frozen parser lost five cases against that control. Historical coverage therefore measures the combined system. The fresh language comparison better isolates the contribution of phrase translation.

On the 48 fresh combined prompts, isolated translation recovered 44 comparisons, 30 diameter links and 36 depth links. All three were correct together on 24 prompts. The other 24 combined prompts were rejected. The integrated parser also rejected 10 of 10 deliberately ambiguous or invalid requests. Review is still required.

The [formula benchmark](results/gen/affine.json) passed 32/32 requests, including both members of 8/8 pairs that initially have identical geometry. Each pass requires the intended parameter graph and four matching solids. The [example STEP audit](results/gen/audit.json) checks the original and three edits.

The final CPU training run took 290 seconds. Validation selected epoch 2 of 6. On 600 held-out synthetic phrases, free generation reproduced 591 complete target sequences. With normalization, validation and rejection enabled, 585 decisions were correct, counting appropriate rejections. These are isolated instructions. The [training notes](GEN_MODEL.md) explain the single seed, overlap checks and selection method.

Treat the historical, language and formula evaluations separately. Many prompts describe the same layouts. All language tests are generated or AI-authored. Accuracy on human requests and physical print quality remain unmeasured.

## What the model generates

The [decoder](GEN_MODEL.md) is a causal transformer trained from random weights. It reads a phrase and emits a short sequence specifying either a comparison or a dimension relationship. Feature numbers and numeric values use typed references to the input. The decoder can generate a target field, source field, source feature or parent, scale and signed offset. Its output vocabulary excludes executable code.

The full pipeline still uses the existing CAD grammar and earlier models. A sentence splitter separates operations from trailing dimension instructions. A phrase extractor recognizes attachment constructions such as “on the … boss” or “attach to …”. The eight literal comparison words go directly to the previous ranking implementation. Other recognized referring phrases go through the new generator. Ranking uses parsed nominal dimensions to choose an earlier plain boss. A chosen attachment stays fixed through edits. Ordinary requests without relative selectors use the checked CNN. The default automatic router remains unchanged. Select Gen-1 explicitly with `--mode gen`.

Each generated relationship must identify compatible named dimensions. The target must have its own explicit starting value. The proposed formula must reproduce it. Forward links, inconsistent units, unconsumed numeric slots and invalid geometry cause rejection. Generated relationships prompt review even when they pass these checks. A wrong formula can produce the right initial shape, which is why the benchmark changes driving dimensions.

## Writing a request

1. Describe the plate and each operation in separate sentences. Give dimensions and signed coordinates with units. Use the [supported operation families](FRAME_GEOMETRY.md).
2. To attach a cut by comparison, describe a single center-referenced plain round boss. Include the comparison in one phrase before a comma. The supported comparisons concern X position, height, diameter and order. State local X and Y for the cut.
3. Give explicit nominal measurements even for dependent fields. Finish with one relationship per sentence, in target feature order. Number operations from one, excluding stock. For example, “Set feature 2 diameter to plate thickness minus 4 mm.” The source can also be an earlier feature or the attached parent.
4. Check the proposed parent and every formula. The editor recalculates dependent dimensions when you change a driver, scale or offset. Select Independent to detach one field. A manual change of parent keeps existing dimension sources. Review them again.

A shared value uses one parameter. Other relationships use `target = scale × source + offset`. Chains can reference earlier derived fields. Text supports length offsets. The [structured geometry interface](AFFINE.md) also supports angular offsets. Arbitrary equations, multiple sources per expression, unrestricted operation histories and direct generation of complete CAD programs remain outside Gen-1.

## Reproduce the example

Follow the [project setup](README.md#run-locally) and [FreeCAD setup](FREECAD.md). Use fresh output directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'import json; print(json.load(open("results/gen/example/proposal.json"))["prompt"])')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen --output runs/review
```

Open the review page, check the proposal and download the reviewed JSON. Export the reviewed dimensions or rebuild the supplied example with its three independent edits.

```sh
"$py" -m cadbench.cad_request export "$HOME/Downloads/reviewed.json" --output runs/my-part
"$py" -m cadbench.cad_request export results/gen/demo/request.json --output runs/example
"$py" scripts/occt-audit.py runs/example --output runs/example-audit.json
```

## Reproduce the evaluation

The [evaluation protocol](GEN_EVAL.md) describes the historical control, independent wording, edit checks and reuse of equivalent predictions. The separate [formula suite](cadbench/gen_affine.py) contains eight instructions on four layouts. It checks the exact dependency graph and compares four solids per request with independently calculated dimensions. Eight pairs share the same original geometry and require different responses to the same edit. The formula prompts were written during development with knowledge of supported syntax. They are a functional test. The independent wording suite is the stronger language test.

```sh
"$py" scripts/gen-report.py runs/results.html
"$py" scripts/gen-data.py runs/data.zip
"$py" -m cadbench.gen_eval --output results/gen --verify
"$py" -m cadbench.gen_eval --output runs/comparison --jobs 6 --full
"$py" -m cadbench.gen_eval --current --output runs/released --jobs 6
"$py" scripts/gen-followup.py runs/released runs/followup.json
"$py" -m cadbench.gen_affine runs/formulas.json
"$py" -m cadbench.gen_diagnostics runs/token-test.json
make test
```

The replay verifies stored evidence and regenerates decisions. The full run rebuilds historical geometry as well. The training export contains the exact supervision and separate evaluation inputs. Retraining replaces the published generator weights and training record, so use a separate checkout for experiments.
