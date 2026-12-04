# FormaCAD Gen-11

Gen-11 generates editable plates with up to six supported features, interprets numeric follow-ups using recent edits and searches for feasible dimensions when a requested change fails geometry checks. The system still requires review. It can produce a valid solid with unintended relationships.

## Try the complete example

Follow [local setup](README.md#run-locally) and use a new output folder for each run.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs
prompt=$("$py" -c 'from cadbench.example11 import PART; print(PART)')
"$py" -m cadbench.chat11 --prompt "$prompt" --output runs/my-chat11
```

Open the initial review page. Verify the hole, window, pocket and boss. If the unchanged interpretation is correct, type `accept` in the terminal. To use a browser modification or resolve a choice, download the reviewed JSON and restart with `--reviewed path/to/reviewed.json` in a new output folder.

Enter the following messages one at a time.

```text
Set the hole Y to -8 mm
Set the boss height to 6 mm
Could you make the previous dimension -12 mm instead?
Link the boss diameter to twice the hole diameter plus 1 mm
Link the window X to halfway between the hole X and the pocket X minus 2 mm
Set the pocket depth to 10 mm
/fit 2 0.5
/apply 1
/save
/quit
```

The contextual edit changes the hole’s Y and preserves the boss height. Three linked coordinates follow. The requested pocket depth would cut through the 10 mm plate. The conversation preserves the previous graph and explains the refusal. The search finds 9.5 mm. Selecting it leaves a 0.5 mm floor.

Download the [initial review](results/gen11/demo/initial.html) or [final editor](results/gen11/demo/review.html) and open locally. Inspect the [conversation](results/gen11/demo/session.json), [search record](results/gen11/demo/search.json), [FreeCAD document](results/gen11/demo/native/part.FCStd), [CadQuery program](results/gen11/demo/native/part.py) and [STEP solid](results/gen11/demo/native/part.step). The [OCCT audit](results/gen11/audit.json) checks the original export and three edited STEP files. Tests reimport both editable formats and compare all four states with an independent construction.

Use `--resume path/to/session.json` to branch from any saved turn. The loader replays the session and checks consistency. Browser edits affect only the downloaded copy, which clears saved edit trials. The terminal command `/save` preserves trials. Keep private prompts, sessions and weights out of version control.

## Architecture and limits

* **Longer designs.** The [new reader](MODEL11.md) predicts operations, field ownership and reference sources. It supports four to six centered plate features drawn from through holes, rectangular windows, round pockets and cylindrical bosses. Name features in order. The combined `--mode gen11` compares both new checkpoints with the earlier readers, checks geometry and can request clarification. Exact agreement can retain an earlier route. Use `gen11-whole` for the larger long reader alone or add `--long-weights weights/model11_small.pt` for the compact reader. Automatic mode is unchanged.
* **Ordered dimensions.** Gen-10 misassigned two window widths described using “respectively”. Gen-11 checks simple ordered millimetre lists against the actual proposed fields and asks for separate dimensions when it cannot verify the mapping. This is a development fix informed by a known error. Refusal gets no credit for a valid design.
* **Conversation.** The [edit transformer](DIALOG11.md) uses recent accepted fields to interpret a limited set of numeric follow-ups. Explicit edits, formulas, clarification and undo retain the existing grammar. The session records the interpreted command and route. Check the interpretation before exporting. The model cannot conduct unrestricted dialogue or freely restructure a part.
* **Historical language.** The [field ranker](HUMAN11.md) learns from attributed CAD documentation. Use `/rank pocket depth` for suggestions among independent fields. It also shows two text baselines and cannot change the design. No independent participant requests were available. Both geometry generation and contextual editing use synthetic supervision.
* **Correction.** After a refused, unambiguous numeric edit, `/fit TOLERANCE STEP` searches a grid centred on the requested value, in millimetres. The search tests both directions and returns all ties at the first feasible distance. It skips the unchanged original value, preserves every other independent parameter and propagates links. It checks the nominal solid and supplied edit trials with two construction paths. The grid allows 1–100 increments per direction. It does not guarantee a continuous optimum, mechanical suitability or printability. Inspect the displayed changes before `/apply N`. The selected alternative is rechecked and recorded as an explicit, undoable instruction.

## Measured results

| Long-design evaluation | Gen-10 | Combined Gen-11 | Compact alone | Larger alone |
|---|---:|---:|---:|---:|
| Labelled dimensions | 0/9 | 9/9 | 9/9 | 9/9 |
| Deferred dimensions | 0/9 | 9/9 | 9/9 | 9/9 |
| Templated prose | 0/9 | 9/9 | 9/9 | 8/9 |
| Correct named links across descriptions | 0/165 | 165/165 | 165/165 | 160/165 |
| Missing-field controls blocked | 9/9 | 9/9 | 9/9 | 9/9 |
| Collision controls blocked | 9/9 | 9/9 | 9/9 | 9/9 |

The compact checkpoint alone matched the combined result on these cases. No exact prompt, graph or dimension-independent graph structure repeated the longer training corpus. Five of nine feature orders appeared in training. There are 55 links across the nine designs, tested three ways each.

On [nine freer rewrites](results/gen11/prose.json) of those same layouts, Gen-11 verified **1/9** and refused eight. Gen-10 refused all nine. Neither returned a wrong design. Both Gen-11 sizes solved only the final description, which used explicit feature numbers. These AI-written requests were added after seeing the template scores, with no subsequent tuning. The large gap makes varied human descriptions a higher priority than increasing model size again.

On the earlier wording set both generations verified 210/222 valid descriptions and blocked 50/50 controls. The only outcome change was the window-width error, now a refusal. Across all 317 wording cases Gen-11 made no incorrect direct proposal. The separate historical regression still includes incorrect proposals.

The [45 additional probes](cadbench/long11_cases.py) were fixed before scoring. Nine layouts each have labelled, deferred and prose variants, plus a missing-field and a coincident-feature control. These are correlated AI-written templates. The [wording comparison](results/gen11/wording.json) checks exact named graphs and matching nominal and edited solids. Each edit perturbs all independent drivers by distinct amounts. Refusals and blocking questions count as successful only for controls. All 272 earlier wording cases were rerun and the Gen-10 records checked against their published baseline.

### Transformer scaling

The compact reader has 95,756 parameters. The larger one has 1,055,332. Both trained from scratch for six epochs on the same 2,560 synthetic programs. The [corpus audit](results/gen11/corpus11.json) replayed all annotations and verified all nominal solids. Of these designs, 2,554 contain links.

On the [separate scaling comparison](results/gen11/scaling.json), both constrained readers recovered 144/144 named graphs, including 72 with unseen operation orders. Without the new label and reference restrictions, the compact model recovered 136 and the larger one recovered 144. The assignment solver and evidence checks remained active in both conditions. Twelve sampled target graphs passed original and edited geometry checks. These generated requests share training template families. Only one run per size was measured. The clearest scaling benefit here was reduced dependence on explicit decoding rules. Local training took about 89 seconds for the compact reader on one CPU thread and 395 seconds for the larger reader on four threads. Concurrent workloads differed, so these are descriptive timings.

### Conversational editing

| Evaluation | Gen-10 | Gen-11 |
|---|---:|---:|
| Earlier scripted actions | 40/40 | 40/40 |
| Earlier original and edited solids | 17/17 | 17/17 |
| Earlier alternative phrasings | 6/12 | 9/12 |
| New branches with correct action and graph | 12/32 | 31/32 |
| Requested edits completed in those branches | 0/19 | 18/19 |
| Wrong edits applied in those branches | 0 | 0 |

The [conversation comparison](results/gen11/dialog.json) starts from reviewed graphs. Gen-10 refused all 32 new branches. Twelve of those refusals were appropriate. Gen-11 handled all 13 controls, including one clarification. Masking the recent field inputs reduced raw implicit field selection from 83/83 to 8/83 in a separate synthetic diagnostic. One earlier paraphrase shared an abstract training input after normalization. Excluding it gives 6/11 for Gen-10 and 8/11 for Gen-11. The additional branches were available while developing wording checks. Treat both comparisons as development results.

All eight [geometry correction fixtures](results/gen11/repair.json) matched their expected alternatives, including equal-distance choices, linked positions, a narrower saved plate and two cases with no permitted solution. These checks measure a bounded deterministic search.

### Historical language

The optional ranker trained on 1,098 descriptions paired with parameter declarations from BOSL2 and build123d. It selected the correct field on 96/129 held-out FreeCAD properties and 30/34 CadQuery examples. Character trigram overlap scored 102 and 31 with alphabetical tie breaking, or 92 and 30 when requiring a unique best match. The neural method reproduced the intended edit on 29/33 rebuildable CadQuery parameters. One other field was unavailable. These results support showing both methods for review.

The [private comparison](HUMAN11.md) can score independently written follow-ups with permission. Historical documentation provides useful field labels, but it cannot establish conversational generalization.

### Historical regression

The [full rerun](results/gen11/summary.json) passed **1,231/1,249**, matching Gen-10 on every recorded outcome and route. No prior predictions were reused to score Gen-11. These suites include questions and rejection tasks. On the 696 historical design requests there were 666 correct direct proposals, three incorrect direct proposals, 23 blocking questions and four refusals. All seven transfer cases and the separate [14 development checks](results/gen11/check.json) passed. Review the editable relationships even when a solid passes validation.

The historical and 317 wording runs used a frozen reader. During those runs I added a check that refuses malformed inputs shorter than seven tokens before selecting feature positions. A [regression test](tests/test_gen11.py) checks the eligible interpretations of all 1,566 prompts. The shortest had 45 tokens, so the new check cannot change those results. The separate rewrite test and demo use the released reader.

## Reproduce

The offline explorer includes a conversation slider, scaling and correction results and searchable individual predictions. It reads committed results without training. The example can be replayed without native export by omitting `--native`. Native export and reimport require [FreeCAD setup](FREECAD.md).

```sh
"$py" scripts/gen11-report.py runs/gen11-results.html
"$py" -m cadbench.example11 runs/example11 --native
"$py" -m cadbench.repair11_eval > runs/repair11.json
cmp runs/repair11.json results/gen11/repair.json
"$py" -m cadbench.wording11 --jobs 3 > runs/wording11.json
cmp runs/wording11.json results/gen11/wording.json
"$py" -m cadbench.prose11 > runs/prose11.json
cmp runs/prose11.json results/gen11/prose.json
"$py" scripts/occt-audit.py results/gen11/demo/native --output runs/audit11.json
```

For training and individual comparisons see the [long reader](MODEL11.md), [conversation](DIALOG11.md) and [historical language](HUMAN11.md) guides. For the historical regression obtain the [seven original transfer files](TRANSFER2.md). The cache stores completed Gen-11 evaluations and checks their input and result hashes. Repeat the command to resume. Use a new cache after changing CAD libraries or the execution environment.

```sh
"$py" -m cadbench.bench11 --sources /path/to/seven-files --jobs 8 \
  --cache runs/gen11-cache --output results/gen11 --verify
"$py" -m unittest discover
```
