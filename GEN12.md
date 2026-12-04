# FormaCAD Gen-12

Gen-12 builds editable plates with up to eight supported features, can attach formulas to the initial description and can prioritize likely corrections after a rejected edit. The generated design still needs review. A geometrically valid model can have the wrong dimensions or dependencies.

[Transformer training](MODEL12.md) · [Human data and private training](HUMAN12.md) · [Correction model](REPAIR12.md) · [Example FreeCAD document](results/gen12/demo/native/part.FCStd) · [CadQuery program](results/gen12/demo/native/part.py) · [STEP solid](results/gen12/demo/native/part.step)

## Try the example

Follow [local setup](README.md#run-locally). Use fresh output directories. The report runs offline in a browser and reads the committed evidence. The command line runs actual inference.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs
"$py" scripts/gen12-report.py runs/gen12-results.html
prompt=$("$py" -c 'from cadbench.example12 import PART; print(PART)')
printf '%s\n' "$prompt"
"$py" -m cadbench.chat12 --prompt "$prompt" --output runs/my-chat12
```

Inspect the proposed design in the local review page. Type `accept` only if the unchanged proposal is correct. For a modified interpretation, download the reviewed JSON and start another conversation with `--reviewed FILE`. Enter these messages one at a time.

```text
Set feature 1 diameter to 11 mm
Set feature 4 height to 7 mm
Could you make the previous dimension 12 mm instead?
Set the pocket depth to 18 mm
/predict-fit 9 0.5
/apply 1
/save
/quit
```

The third edit returns to the hole diameter. Both bosses grow to 26 mm across and the pocket to 28 mm. The plate is 12 mm thick, so the fourth edit is refused without changing the part. The learned search checks two alternatives and proposes 11.5 mm. Inspect the result before selecting it. A separate nearest-first run reaches the same suggestion after checking 26 candidates. The remaining floor is 0.5 mm. Engineering suitability and printability still need assessment.

Download the [initial proposal](results/gen12/demo/initial.html) or [final editor](results/gen12/demo/review.html) to inspect the dimensions locally. The [session](results/gen12/demo/session.json), [learned search](results/gen12/demo/search.json) and [nearest-first search](results/gen12/demo/nearest.json) preserve the decisions. Use `undo` to reverse an accepted change, `/fields` to list parameters and `--resume FILE` to replay a saved session. The [contextual editor](DIALOG11.md) retains its Gen-11 session format. Use numbered features when several have the same kind.

To recreate the example, including the scripted selection and exports, install the [native FreeCAD dependencies](FREECAD.md) and run the following commands. Omit `--native` to replay only the proposal and conversation.

```sh
"$py" -m cadbench.example12 runs/example12 --native
"$py" scripts/occt-audit.py runs/example12/native --output runs/audit12.json
```

The [OCCT audit](results/gen12/audit.json) checks all four STEP files. The integration tests reimport FreeCAD and CadQuery and compare the nominal solid and three edits to an independent construction. Those edits exercise position, size, height and shared dimensions.

## What the reader does

* **Neural generation.** Two pointer transformers predict feature order, field ownership and earlier reference sources. A constrained assignment keeps competing interpretations and checks text evidence. The larger model has 5,057,932 parameters. The compact model has 282,124. Both trained from scratch on the same 4,096 synthetic designs. Supported longer programs use centered holes, rectangular windows, round pockets and cylindrical bosses on a rectangular plate.
* **Explicit prose.** A separate [grammar](cadbench/language12.py) reads complete phrases, including coordinate pairs, named earlier features, shared groups of fields and reversed coordinates. It must account for all fields. A complete reading constrains competing guesses, even if the proposed solid fails. The trace distinguishes grammar output from transformer output. When readers agree, the first matching neural route can receive the proposal with corroborating evidence.
* **Formulas.** Append one or more sentences beginning with `Then link` to an unambiguous whole program. For example, `Then link feature 3 X to halfway between feature 1 X and feature 4 X.` Each formula must agree with the supplied nominal value. The compiler checks source names, cycles, repeated targets and geometry. Use subsequent conversation edits to intentionally change a value. Formula parsing is explicit and supports affine sums, factors and offsets.
* **Correction.** Use `/predict-fit TOLERANCE STEP` to try likely feasible distances first. The small network learned from candidate outcomes on 320 synthetic designs. Each returned value passes deterministic checks, including saved edit trials. The report indicates whether closer distances were exhausted. Use `/fit` for guaranteed nearest choices on the same finite grid. Both searches vary a single independent dimension and require explicit selection. Neither guarantees a continuous optimum.
* **Human language.** The optional `/rank DESCRIPTION` command suggests independent fields using historical CAD documentation and two text baselines. It cannot edit the part. No participant descriptions were available for public design or dialogue training. The [private workflow](HUMAN12.md) provides ten blank collection cards, separate training and evaluation layouts, consent and annotation checks, local retraining and per-writer scoring. Keep contributions and derived artifacts private.

Use `--mode gen12` with `cadbench.cad_request propose` for the combined reader. Automatic mode is unchanged. Use `--mode gen12-whole` to isolate the selected Gen-12 reader with constrained decoding and geometry checks. Both modes accept `--long-weights PATH`. The combined mode still compares the compact checkpoint and prior readers. Conversations also accept `--long-weights` with `--prompt`.

## Results and boundaries

### Language and complex designs

| Evaluation | Gen-11 | Combined Gen-12 | Compact alone | Larger alone |
|---|---:|---:|---:|---:|
| Earlier free descriptions | 1/9 | 7/9 | 1/9 | 1/9 |
| Earlier labelled, deferred and templated prose | 27/27 | 27/27 | 27/27 | 27/27 |
| New free descriptions | 0/10 | 5/10 | 1/10 | 1/10 |
| Same ten layouts with labelled dimensions | 6/10 | 10/10 | 10/10 | 10/10 |
| Compatible formula extensions | 0/3 | 3/3 | 0/3 | 0/3 |
| Missing dimensions and collisions blocked | 20/20 | 20/20 | 20/20 | 20/20 |
| Conflicting formula extensions blocked | 3/3 | 3/3 | 3/3 | 3/3 |

The combined system passed 353/372 wording cases, up from 335. There were no incorrect direct proposals on this set. Six earlier and four new free descriptions succeeded through the explicit grammar. Each individual reader solved only one request in each free set. All 62 links in the ten labelled designs were correct. Free wording recovered 32 of those links across five accepted designs. Four of the ten feature orders occurred in training. No exact new prompt or base graph repeated the primary training set.

The initial run verified two of three compatible formulas. It failed to recognize a pocket referred to by feature number and also refused the corresponding conflict for that reason. After adding numbered depth resolution, the valid case succeeds and the conflict fails on its dimensions. The [before and after records](results/gen12/formula_fix.json) preserve the original outcomes. Treat the revised score as a development result. The isolated readers decline every formula suffix, including the controls. The combined reader checks numerical agreement. A separate regression test covers conflicting operation descriptions such as a through pocket with a specified recess depth.

The [wording comparison](results/gen12/wording.json) reruns both generations on 372 requests. It checks the 326 earlier Gen-11 decisions against their pinned records. The 46 new probes use ten AI-written layouts, each with a freer and a labelled description, one missing dimension and one collision. Three layouts also have compatible and conflicting formulas. Descriptions of one layout are correlated. The new cases were fixed before scoring. The earlier nine rewrites were visible while developing the explicit grammar.

A valid request passes only if the named editable graph, original solid and perturbed solid match. The perturbation changes all independent dimensions by distinct amounts. This is a finite check. Refusals and blocking questions pass only on controls. A correct refusal earns no design credit.

### Transformer size and wording

All [4,096 training graphs](results/gen12/corpus12.json) passed annotation and nominal solid checks. The [paired comparison](results/gen12/scaling.json) checks both nominal and edited geometry for 120 additional layouts. Each has two descriptions. Across [three seeds](results/gen12/scaling_repeats.json), both sizes recovered 120/120 familiar descriptions and refused every rewrite. Relaxing the additional role and reference constraints gave the larger reader 4–10 extra familiar successes per seed.

The [wording swap](results/gen12/scaling_language.json) isolates the failure. Replacing only the stock description dropped both models to 0/120. Replacing only feature wording gave 3/120 for the compact model and 0/120 for the larger model. All misses were refusals. The primary results alone provide little reason to increase parameter count again.

The [additional compact reader](results/gen12/diverse.json) recovered 116/120 of the diagnostic rewrites and retained 120/120 familiar successes after half the training descriptions were rephrased. On a fresh generated template family all three standalone readers refused all 60 valid requests and all 60 missing-thickness controls. They each solved only 1/9 earlier and 1/10 new free descriptions. The extra checkpoint is optional. These results show a large gain close to the revised training language and little evidence of broader transfer.

### Geometry-aware correction

The [correction comparison](results/gen12/repair.json) includes 64 larger plates and a separate 24-case diagonal collision stress test. Learned ordering found all 74 feasible grids, exhausted all 14 impossible grids and returned 75 verified choices including ties. All choices replayed and could be undone. It used 246 candidate checks versus 1,496 for nearest-first, an 83.6% reduction. Both methods performed 82 successful solid-pair comparisons. Many rejected candidates fail inexpensive analytic checks. The count reduction does not establish an equivalent runtime improvement.

Learned ordering matched the nearest choices in 47/50 feasible larger-plate cases and 13/24 diagonal cases. The largest extra movement was 1.5 mm. A simple bounding-box heuristic used 242 checks and matched 44/74 nearest choices. Diagonal window corners remain difficult. The learned model is optional.

### Historical language

The historical field ranker trained on 2,769 distinct descriptions from BOSL2, build123d and trimesh. Across FreeCAD, CadQuery and JSCAD it identified 206/251 fields, compared with 203 for Gen-11 and 209 for character trigrams with alphabetical tie breaking. Correctly reproduced CadQuery edits fell from 29/33 to 26/33. These results justify retaining all three suggestions for review. Historical source attribution cannot independently attest to every author's writing process. An initial verification reported a mismatch despite matching weights. Its cause was unresolved. Two subsequent independent refits, including a fresh download, reproduced the report byte for byte.

### Historical regression

The [historical rerun](results/gen12/summary.json) passed 1,231/1,249, matching Gen-11 with no gained or lost cases. Each Gen-12 case was recomputed. The separate [14 development checks](results/gen12/check.json) also passed. The 696 historical design requests still include three incorrect direct proposals, alongside 666 correct direct answers, 23 blocking questions and four refusals. These errors are a reason to inspect design intent even after successful solid checks.

For the next iteration, collect independent descriptions before changing model size. Split by writer and design, measure plate interpretation separately from feature interpretation and test whether a model can request one missing detail while preserving the rest of the graph.

## Reproduce the comparisons

Use the environment above. See the linked training guides for sources, architecture, seeds and hardware. For the historical suites, obtain the [seven original transfer files](TRANSFER2.md). The historical cache includes source and weight fingerprints. Use a fresh cache if libraries or runtime settings change.

```sh
"$py" -m cadbench.wording12 --jobs 3 > runs/wording12.json
cmp runs/wording12.json results/gen12/wording.json
"$py" -m cadbench.bench12 --sources /path/to/seven-files --jobs 6 \
  --cache runs/cache12 --output results/gen12 --verify
"$py" -m cadbench.diverse12 evaluate > runs/diverse12.json
cmp runs/diverse12.json results/gen12/diverse.json
"$py" -m unittest discover
```

The [additional compact experiment](cadbench/diverse12.py) replaces the wording of every other training graph. It keeps the graph count, seed, architecture dimensions, epochs and optimizer settings fixed. The vocabulary changes, bringing the parameter count to 283,756. This is one fit. Its primary rewrite comparison is a development result because those failures informed augmentation. A separate template family supplies 60 new layouts and 60 missing-thickness controls. The two AI free-description sets provide a further check on transfer. The experiment compares standalone readers before combined selection. It verifies exact graphs against targets checked in their original and edited states. It does not measure general conversation accuracy.

```sh
"$py" -m cadbench.diverse12 train --device cpu --weights runs/diverse12.pt
variant=$("$py" -c 'import json; print(json.load(open("results/gen12/scaling.json"))["rows"][1]["text"])')
"$py" -m cadbench.cad_request propose "$variant" --mode gen12-whole \
  --long-weights weights/model12_diverse.pt --output runs/diverse-proposal
```

For GPU training use the [isolated CUDA setup](MODEL12.md#reproduce) and pass `--device cuda`. Results of a refit can vary with device and software versions. The primary release keeps the original checkpoints and reports the additional experiment separately.
