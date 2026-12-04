# FormaCAD Gen-6

Gen-6 can generate a complete, editable plate program from one description. A second model decides whether some competing interpretations need a question. A third learns which parameter edit to test in OCCT. The released pipeline keeps these responsibilities separate so each prediction can be checked.

## Try an editable example

Follow [local installation](README.md#run-locally) and the [FreeCAD setup](FREECAD.md). Use fresh output directories. Automatic routing is unchanged.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.example6 import PATTERN; print(PATTERN)')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen6 --output runs/my-pattern
"$py" scripts/gen6-report.py runs/gen6-results.html
```

Open the review page or the offline benchmark explorer. The example asks for three rectangular windows in one sentence. The transformer emits the stock, sketch cut, Y pattern and top chamfer, followed by an end token. The original pitch is 16 mm. The learned stress test selects 11.2 mm, which makes adjacent 12 mm windows overlap. OCCT rejects the trial. The proposed design retains its original dimensions.

Inspect the [FreeCAD model](results/gen6/demo/part.FCStd), [CadQuery program](results/gen6/demo/part.py), [STEP solid](results/gen6/demo/part.step) and [audit](results/gen6/audit.json). The example contains three fully constrained sketches. Tests reimport both editable formats and compare the nominal solid and five valid edits against the reference. Geometry checks do not certify printability, strength or fit.

Try DIRECT or CHOICE from [the example module](cadbench/example6.py) in place of PATTERN. DIRECT opens the selected slot and retains the alternative. CHOICE waits for the user to select a top or bottom bevel. Switching choices discards unsaved edits. Review and save the intended JSON before exporting.

```sh
"$py" -m cadbench.cad_request answer runs/my-choice/proposal.json --choice 2 --output runs/chosen
"$py" -m cadbench.cad_request export /path/to/reviewed.json --output runs/my-export
```

## What is learned

| Component | Training signal | Decision |
|---|---|---|
| [Whole-program transformer](WHOLE6.md), 44,350 parameters | 5,400 synthetic requests with operation sequences and numeric roles | Generate operations in order and bind signed measurements to fields |
| [Clarification classifier](ASK6.md), 98,695 parameters | 1,920 synthetic sentences, plus a separate cutoff selection set | Open a supported default or retain a blocking question |
| [Geometry model](FEEDBACK6.md), 649 parameters | 800 actual OCCT edit outcomes on 128 linear patterns | Choose one hypothetical edit to rebuild |

These sizes describe the new components. Full inference also loads earlier models. The [historical human-language adviser](HUMAN5.md) is retained for fallback hints. No new human responses were collected. The release was trained locally from project data, with no rented GPU.

### Generation and language

Use `--mode gen6-whole` to isolate the new transformer. It takes the complete normalized prompt, with no supplied operation boundaries, and predicts a variable-length program. The supported family is a plate with one center-referenced hole or rectangular through cut, an optional line or grid pattern and an optional exterior finish. Signed pitch and dimensions stay editable. Counts are fixed. Deterministic validation, lowering, explicit alternative expansion, geometry checks and review still run in this mode.

Use `--mode gen6` for the full parser. It tries the whole model alongside the earlier paths. Identical named graphs for the same reading keep the whole-model bindings. Different interpretations can reach the chooser. When no solid survives, an [auditable wording retry](cadbench/language6.py) can split joined instructions and restate explicit dimension references, sums and shared drivers. The proposal retains both texts. Earlier benchmark failures informed those rules. The retry is disabled in standalone mode. Gains from rewritten relationships measure the combined pipeline.

Inspect the selected route, operation trace, normalization, policy and feedback in the proposal. A legacy route can lack a replayable neural program. New whole-program proposals are replayed from the generated trace before being returned.

### Clarification and geometry

The classifier only resolves a narrow disagreement between two otherwise aligned candidates about slot orientation or reflection. The evidence must support the existing default. Alternatives remain available. The 0.95 cutoff was selected on synthetic validation data and is not a user-intent probability. Explicit uncertainty can reopen a question. In a controlled candidate experiment the learned policy opened 9/12 correct defaults, up from 1/12, and asked on all 24 ambiguous presentations. This bypassed parsing and reused layouts.

On 36 held-out grids the stress model found a failing edit on all 32 vulnerable designs using one trial per design. A clearance rule tied that result and classified 292/294 individual edits correctly versus 277/294 for the network. The simpler rule remains a strong baseline. The selected trial never replaces a requested dimension. These tests cover the sampled perturbations only.

A [three-seed joint training experiment](JOINT6.md) also propagated geometry loss into a copy of the whole transformer. Mean failure-ranking ROC AUC moved from 0.545 to 0.550. One joint fit lost two language programs. Neither approach beat constant training prevalence on mean squared probability error. I kept the separately trained scorer in the release. No stress-test gradient updates the shipped generator.

## Benchmark results

| Earlier comparison | Gen-5 | Full Gen-6 |
|---|---:|---:|
| Historical correct without blocking choice | 657/696 | 666/696 |
| Historical choices required | 32 | 23 |
| Historical wrong direct returns | 3 | 3 |
| Historical matches including provisional defaults | 687/696 | 687/696 |
| Earlier language | 211/240 | 236/240 |
| Explicit dimension sharing | 20/32 | 32/32 |
| Paired language challenge, valid prompts | 26/32 | 32/32 |
| Published examples, nominal and edited | 7/7 | 7/7 |
| Required placement questions | 10/10 | 10/10 |
| Invalid controls refused | 28/28 | 28/28 |

All nine newly automatic historical choices were correct. The 43 additional passing descriptions in the main comparison came through the wording retry. No prior pass was lost. These are development gains. The model selected the whole-program route on six main prompts, including two published examples. Inference ran on all 1,153 inputs. The runner reused 1,037 matching geometry scores.

| Earlier advanced comparison | Gen-5 | Standalone Gen-6 | Full Gen-6 |
|---|---:|---:|---:|
| Complete programs with edited geometry | 25/36 | 32/36 | 36/36 |
| Composition, including questions and controls | 18/18 | 18/18 | 18/18 |
| Gen-5 wording stress test | 13/18 | 18/18 | 18/18 |

The earlier parser recovered the four advanced frame cases the standalone transformer refused. Gen-5 wording failures were available during development. The separate 24-prompt evaluation below gives a better indication of remaining language limitations.

A direct match passes the required design checks with no blocking choice. Review reminders may remain. A provisional match can still need an answer. Wrong direct returns are reported separately. Invalid controls pass on refusal. Ambiguity tasks require the intended selectable alternatives. A rejection can reflect unsupported language even on an impossible design.

The [independent wording set](BLIND6.md) was frozen separately and contains 24 AI-authored cases across six layouts. Gen-5 and full Gen-6 both matched 8/12 explicit designs, asked the six required questions and rejected all six invalid controls. Both refused four valid descriptions. Standalone scored 15/24 overall. These results provide no measured improvement on that new wording set.

The standalone model recovered all 36 reserved operation combinations, including edited geometry, after training changes informed by development failures. Those cases use only six distinct operation combinations. Avoid extrapolating their score to unfamiliar language or general CAD construction.

### Evidence and reproduction

The [comparison runner](cadbench/bench6.py) supplies only prompts to inference. The [main scores](results/gen6/scores.jsonl) use pinned Gen-5 decisions and fresh full Gen-6 inference on 1,153 requests. Unchanged graphs with identical ordered bindings can reuse the prior score for that same request. The runner rescores changed graphs, rechecks question and rejection controls, and reimports the seven pinned upstream originals. The [summary](results/gen6/summary.json) counts reused scores. Changed predictions are stored alongside the results. Unchanged earlier designs can be traced through the matching Gen-5 and Gen-4 records.

The [advanced comparison](results/gen6/advanced.json) runs all three modes on 72 earlier requests. The 36 frame cases require exact editable graphs and matching nominal and edited solids. The 18 composition and 18 earlier wording cases retain their respective Gen-5 criteria. These are development comparisons. The explorer separates them from the new wording set. Do not aggregate overlapping layouts as independent samples.

Place the [seven pinned originals](TRANSFER2.md) in one folder. Verification repeats the comparisons and checks saved records. To write a new comparison, omit `--verify` and choose a fresh output directory. Component guides include training commands and limitations.

```sh
mkdir -p runs
"$py" -m cadbench.bench6 --sources /path/to/seven-files --output results/gen6 --jobs 4 --verify
"$py" -m cadbench.bench6 --advanced --output results/gen6 --jobs 4 --verify
"$py" -m cadbench.blind6 > runs/wording6.json
cmp runs/wording6.json results/gen6/blind6.json
"$py" -m cadbench.example6 runs/examples6
"$py" scripts/occt-audit.py results/gen6/demo --output runs/audit6.json
"$py" -m unittest discover
```

## Next experiment

Collect independently written, consented requests with reviewed graphs, revisions and clarification answers. Hold out both writers and layouts. Extend whole-program decoding to several independent features and explicit references between them. Compare the learned geometry model with clearance checks on curved or attached features, where rectangular clearances are less informative.
