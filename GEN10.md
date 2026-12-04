# FormaCAD Gen-10

Gen-10 reads measurements, assigns them to features and proposes an editable plate. After review, a local conversation can change dimensions, resolve an ambiguous reference and create a formula with several inputs. Each accepted edit rebuilds the solid. A session records the instructions, decisions and resulting graphs.

## Try a conversation

Follow [local setup](README.md#run-locally). Use fresh output directories. Run the following from the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.example10 import PART; print(PART)')
"$py" -m cadbench.chat10 --prompt "$prompt" --output runs/my-chat
```

Open the initial review page. If the interpretation is correct, type `accept` in the terminal. If you change the design in the browser, download the reviewed JSON and start with `--reviewed path/to/reviewed.json` in a new folder. A blocking choice also needs review before editing.

Try these instructions one at a time.

```text
Set the boss diameter to twice the hole diameter plus 1 mm
Link the window X to halfway between the hole X and the boss X plus 2 mm
Link the boss Y to opposite of the window Y plus 2 mm
Set the hole Y to -1/2 inch
Increase it by 1 mm
Set its diameter to 1 cm
/fields
/quit
```

The final hole and window share Y = −11.7 mm. The boss moves to Y = 13.7 mm and grows to 21 mm in diameter. The terminal prints a new preview and a session path after each successful edit. Use `--resume` with a saved session to branch from an earlier turn. The [editing guide](DIALOG10.md) lists supported commands, clarification, undo and export. Keep private sessions outside version control.

Download the [offline editor](results/gen10/conversation/review.html) to experiment with the final dimensions. Inspect the [FreeCAD document](results/gen10/conversation/native/part.FCStd), [CadQuery program](results/gen10/conversation/native/part.py), [STEP solid](results/gen10/conversation/native/part.step) or [saved conversation](results/gen10/conversation/session.json). The [OCCT audit](results/gen10/audit.json) checks four STEP files. Tests reimport the editable documents and compare the starting solid of the export and three edits against independently constructed references.

## What is learned

* The [dimension reader](MODEL10.md) combines transformer predictions with explicit field labels, unit rules and a constrained assignment of values and links. It covers two or three supported features on a centered plate. Earlier readers provide other operations. Use `cadbench.cad_request propose` with `--mode gen10` for combined inference. Automatic mode is unchanged.
* The combined pipeline compares earlier interpretations and the new decoder with both checkpoint sizes. Matching graphs share one review. An earlier explicit reading can take priority. Competing graphs can trigger clarification. Inspect the selected route and source. A valid solid can still encode the wrong intent.
* The [follow-up editor](DIALOG10.md) uses a deterministic grammar, conversation focus and geometry checks. It supports linear combinations, offsets, chained links, corrections and undo on a subset of centered features. It cannot freely redesign the part or interpret arbitrary dialogue. Bare follow-up lengths use millimetres.
* The [historical measurement detector](HUMAN10.md) is a separate experiment. No new independently written request and graph pairs were available. The public graph readers trained on 6,400 synthetic pairs. A private refit command accepts consented annotations and separates writers and layouts for evaluation.

## Benchmark results

| Evaluation | Gen-9 | Combined Gen-10 | Larger reader alone |
|---|---:|---:|---:|
| Earlier Gen-9 valid descriptions | 20/34 | 30/34 | 27/34 |
| Correct live links in those descriptions | 31/46 | 42/46 | 33/46 |
| Assignments made after introducing another feature | 5/10 | 10/10 | 9/10 |
| Changed reference source | 2/4 | 4/4 | 4/4 |
| Earlier Gen-9 controls blocked | 20/20 | 20/20 | 20/20 |
| New metric descriptions | 8/8 | 8/8 | 7/8 |
| New mixed-unit descriptions | 8/8 | 8/8 | 7/8 |
| New conversational descriptions | 0/8 | 3/8 | 3/8 |
| New controls blocked | 8/8 | 8/8 | 8/8 |
| Earlier synthetic multi-feature requests | 128/128 | 128/128 | 59/128 |

**One incorrect direct answer remains in the 272 wording cases.** Both combined pipelines misread the request that specified two window widths “respectively”. They linked widths and assigned the wrong length. Name each window and dimension explicitly, review the graph and try an edit. Both isolated checkpoint sizes also misassigned a pocket depth in the same layout presented in two unit systems. The combined pipeline recovered both through its earlier explicit reader.

Of the 34 earlier valid descriptions, combined Gen-10 asked two blocking questions and refused two. It made no wrong direct proposal on that subset. The new valid descriptions improved from 16/24 to 19/24. All eight mixed-unit descriptions passed alongside their altered controls.

The [wording run](results/gen10/wording.json) regenerated all 240 earlier cases and checked every Gen-9 decision against the published record. The 34 earlier valid descriptions informed decoder development. The [new measurement cases](cadbench/measure10_cases.py) were frozen before evaluating either checkpoint. Each of eight layouts has a metric, mixed-unit and conversational description plus an incomplete or contradictory control. All prompts are AI-written. These repeated descriptions are correlated.

Verification requires the exact named graph and matching original and edited solids. The edit perturbs each independent driver by a distinct amount in one rebuild. A control passes when the pipeline refuses or asks a blocking question. The [smaller reader comparison](results/gen10/measure.json) also checks training overlap. No exact normalized prompt or full graph repeated the shared training corpus. All eight operation orders and six graph structures were familiar.

The [historical rerun](results/gen10/summary.json) evaluated 1,249 cases using Gen-10 predictions, with local checkpoints to resume interrupted work. No Gen-9 score was substituted. Both generations passed 1,231 cases under the individual suite criteria. Every recorded decision and selected route matched. Earlier readers handled the historical cases. All seven transfer designs and [14 development checks](results/gen10/check.json) passed.

In the 696 historical design requests there were 666 correct direct proposals, **three incorrect direct proposals**, 23 questions and four refusals. Including correct provisional interpretations gives 687 matches. This historical suite is separate from the wording comparison above.

### What scaling changed

The larger reader has 284,524 parameters across two transformer layers. The smaller one has 99,020 parameters and one layer. Both trained from scratch with the same 6,400 examples and eight epochs. The [controlled comparison](results/gen10/scaling.json) crosses both sizes with both decoders and checks exact graphs before geometry. Each size has one training run.

On 198 earlier valid wording cases the new decoder recovered 122 graphs with the smaller model and 120 with the larger one. The models agreed on 116 correct graphs. On 512 synthetic holdouts, the larger reader made two wrong proposals and the smaller made five. Exact counts were 456 and 459 respectively. On equivalent mixed-unit inputs with an explicit default, the new decoder recovered 451 and 452. The original decoder refused all such inputs. These results support improving measurement interpretation before scaling further.

### Human writing and conversation

The optional detector trained on 103 historical FreeCAD passages. Across training and evaluation, 54 measurements were checked against native document properties or sketch constraints. On a held-out FreeCAD chapter the historical detector classified 40/43 numeric mentions correctly, compared with 27/43 for synthetic training and 43/43 for an explicit-unit rule. On CadQuery it scored 45/70, compared with 61/70 and 51/70 respectively. Cross-project performance is why this detector remains optional.

The [dialogue benchmark](results/gen10/dialog.json) starts from reviewed graphs. Seven development scripts matched all 40 expected actions, including questions, refusals and undo. All 17 final and edited solids matched. Of 12 alternative follow-up phrasings, six worked and six were refused. The separate example command starts from the neural proposal and verifies every turn against the saved conversation. None of these scores estimates independent human conversation accuracy.

## Reproduce

The offline comparison reads the committed reports and checkpoints. Open the generated HTML locally. Move the slider through the conversation or filter the individual predictions by outcome.

```sh
mkdir -p runs
"$py" scripts/gen10-report.py runs/gen10-results.html
"$py" -m cadbench.example10 runs/demo-chat
"$py" -m cadbench.wording10 --jobs 3 > runs/wording10.json
cmp runs/wording10.json results/gen10/wording.json
"$py" -m cadbench.measure10 > runs/measure10.json
cmp runs/measure10.json results/gen10/measure.json
"$py" -m cadbench.dialog10_eval > runs/dialog10.json
cmp runs/dialog10.json results/gen10/dialog.json
"$py" -m cadbench.scaling10 > runs/scaling10.json
cmp runs/scaling10.json results/gen10/scaling.json
"$py" scripts/occt-audit.py results/gen10/conversation/native --output runs/audit10.json
```

For the historical regression obtain the [seven original transfer files](TRANSFER2.md) and follow [FreeCAD setup](FREECAD.md). For the historical detector use the pinned upstream sources in the [human data guide](HUMAN10.md).

```sh
"$py" -m cadbench.bench10 --sources /path/to/seven-files --jobs 8 --output results/gen10 --verify
"$py" -m cadbench.human10 verify
"$py" -m unittest discover
```

## Next experiment

Gather independently written requests and follow-ups with permission. The [offline follow-up form](scripts/followup10.html) and [private scoring procedure](HUMAN10.md#collect-independent-follow-up-wording) are ready for a separate evaluation group. Record the intended graph after every turn, including questions and rejected changes. Hold out complete writers and layouts. Compare a learned edit parser against the grammar on the same conversations. Track incorrect changes, unnecessary refusals and how often a dependent dimension still follows the intended driver after an edit.

## Resume a long historical benchmark

For a fresh run use the ordinary command above. On a machine where a long job may be interrupted, this alternative stores each completed evaluation locally. Run the same command again to resume. The final comparison uses the same historical scorer, input order and summary. The development checks always run again.

```sh
"$py" -m cadbench.resume10 --sources /path/to/seven-files --jobs 8 \
  --cache runs/regression-cache --output results/gen10 --verify
```

Keep the cache outside the transfer source directory. Each entry checks the task and result digest. Changes to source files, Python modules or checkpoints select a different cache. Use a fresh cache after changing the CAD runtime or dependencies. Remove `--verify` and supply a new output folder to save an independent report. The historical `reused` count tracks borrowing earlier generations’ scores. It excludes resuming completed Gen-10 evaluations.
