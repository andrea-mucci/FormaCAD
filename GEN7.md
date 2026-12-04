# FormaCAD Gen-7

Gen-7 builds a plate with two or three independent features from a single dimensioned description. A feature can follow an earlier feature when you edit the design. For example, a hole can stay opposite a boss, follow its Y position and share its diameter. A separate repair command can propose changes when the requested geometry fails.

## Try the linked part

Follow the [local setup](README.md#run-locally) and [FreeCAD setup](FREECAD.md). Use fresh output directories. The existing automatic mode is unchanged.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.example7 import PART; print(PART)')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen7 --output runs/my-linked
```

Open the generated review page. Move the first feature along X and watch the linked hole move in the opposite direction. Check the preview, confirm and download the reviewed JSON. Substitute its location below.

```sh
"$py" -m cadbench.cad_request export /path/to/reviewed.json --edit f1_x=-46 --output runs/my-export
```

Inspect the released [FreeCAD document](results/gen7/demo/part.FCStd), [CadQuery source](results/gen7/demo/part.py), [STEP solid](results/gen7/demo/part.step), [edit checks](results/gen7/demo/result.json) and [OCCT audit](results/gen7/audit.json). Reimport tests compare both editable formats to reference geometry before and after five edits.

## Try a repair

The second example puts the boss too close to an edge. Only its X driver may move. The linked hole follows automatically.

```sh
tight=$("$py" -c 'from cadbench.example7 import TIGHT; print(TIGHT)')
"$py" -m cadbench.cad_request repair "$tight" --allow '{"f1_x":[-64,-61,-55]}' --output runs/my-repair
```

The proposal moves the boss from −67 to −61 mm and the hole from +67 to +61 mm. The review page identifies both changes. The report preserves the original program, each attempted change and its checks. No design is exported automatically. An unresolved search produces only a report.

Prompt repair accepts a single explicit multi-feature program before the ordinary solid filter. For existing editable requests, use the [geometry repair CLI](REPAIR7.md). It also supports hypothetical stress edits from Gen-6. Search is deterministic, checks at most 256 combinations, and only changes independent dimensions you allow. OCCT verification covers the original state of each candidate and supplied edits. Manufacturing tolerances, strength and printability still need review.

## Which component produced the part?

* `--mode gen7-whole` isolates the new [transformer](WHOLE7.md). It generates feature types and assigns measurements and cross-feature references. It supports holes, rectangular through windows, round pockets and cylindrical bosses on a plate. Use explicit center X and Y, units, and labelled sizes. Use **recess** or **depth** for a pocket.
* `--mode gen7` also runs earlier parsers for established families such as patterns, finishes and attached features. It retains clarification, alternatives, and stress feedback where applicable. Inspect the selected route and the review page before export.
* A `whole7` result passed the neural score threshold, the explicit evidence check and solid validation. If generation abstains, the same evidence grammar can independently construct an `explicit7` candidate. Its trace retains the neural refusal. This fallback is disabled in standalone mode. Both routes are replayable. Earlier routes keep their own labels.
* The [human-data workflow](HUMAN7.md) trains an optional question adviser on 196 historical excerpts, including 83 additional OCCT passages. Historical attribution is inferred from upstream records. No new volunteer descriptions were available. Both released multi-feature generators trained on synthetic pairs. Use the [offline form](scripts/human7.html) to collect consented descriptions and reviewed designs. Private training currently needs wording the evidence reader can align. Out-of-grammar test requests still count.

## Measurements

### Scaling and generation

| Verified original and edited designs | 47,025 parameters | 1,184,505 parameters | Explicit rules |
|---|---:|---:|---:|
| Unseen operation orders | 61/64 | 63/64 | 64/64 |
| Familiar orders with alternate wording | 63/64 | 64/64 | 64/64 |
| Linked subset across both rows | 116/120 | 119/120 | 120/120 |

The larger configuration gained three verified programs. Its one rejected prediction assigned a measurement to the wrong feature. The rule fallback recovered that request. Both neural models predicted every operation sequence correctly. The benchmark uses a restricted grammar that the evidence checker can parse by itself. These results support keeping the explicit path and collecting more varied examples before scaling again.

Both models trained locally on the same 3,840 synthetic prompts. The larger run took about 4½ minutes with three CPU threads. No paid GPU was used. Independent refits reproduced the weights. For longer jobs use the optional [epoch recovery file](WHOLE7.md#recovering-an-interrupted-fit). The [CPU profile](results/gen7/profile.json) measures single-prompt trace generation on an Intel Core i7-9750H. The median was 8.27 ms for the small model, 19.40 ms for the larger model and 0.054 ms for explicit parsing. Other jobs shared the CPU. These timings exclude geometry and other pipeline stages.

### Full pipeline and wording

| Cases | Gen-6 | Initial Gen-7 | Released Gen-7 |
|---|---:|---:|---:|
| Synthetic multi-feature requests | 4/128 | 128/128 | 128/128 |
| New labelled descriptions | 1/4 | 3/4 | 4/4 |
| New compact descriptions | 0/4 | 0/4 | 1/4 |
| New conversational descriptions | 0/4 | 0/4 | 0/4 |
| Required refusals | 5/6 | 5/6 | 6/6 |

Across 1,249 earlier prompts, the final pipeline retained the Gen-6 pass and fail outcomes. Historical direct matches stayed at 666/696, with 23 blocking choices and three wrong direct returns. Including provisional choices gives 687/696. The advanced comparison stayed at 72/72, the earlier independent wording test at 20/24 and the upstream transfers at 7/7. The runner reused 1,080 unchanged design scores after new inference. The earlier suites mainly exercise the retained routes.

The new full-pipeline design test requires the expected named graph, no blocking choice, and matching reference solids before and after perturbing all independent drivers. Equivalent solids with different graphs can fail. The first 128 prompts overlap the scaling comparison. Count them once.

I fixed the [wording cases](cadbench/wording7_cases.py) before the [initial evaluation](results/gen7/wording7-initial.json). Twelve valid, AI-written descriptions cover just four layouts. Initially Gen-7 passed three valid requests and refused five of six controls. One legacy interpretation shifted a pocket from the plate center reference to the left edge when its requested X position was impossible. That returned a valid solid in the wrong place.

After inspecting those results, I added two [wording rules](results/gen7/wording-update.patch). Pocket depth now maps to recess while plate depth keeps its original meaning. “Linked to feature” can express a shared field. A complete explicit program prevents a conflicting legacy graph from replacing it for the same reading. The final wording scores are development results. The weights stayed fixed. To reproduce the initial comparison, use a separate clean checkout, run `git apply -R results/gen7/wording-update.patch` there and rerun `cadbench.wording7`.

### Repair and human language

The [repair benchmark](results/gen7/repair7.json) found verified alternatives in 24/24 constructed repairable cases. Exhaustive single-driver search solved 16/24. Four already valid cases stayed unchanged and four blocked cases remained unresolved. In a separate replay of earlier stress tests, search found alternatives for 16/32 failures within the specified allowances. Reverting the stress change was excluded.

The expanded adviser improved top operation classification from 62 to 64 correct across 72 historical tests. Wrong hints actually offered rose from three to five. The existing adviser remains the default. Select the expanded one with `--intent-weights weights/human7.pt`. Neither is responsible for approving a design.

A separate [encoder experiment](results/gen7/human/joint.json) trained copies of the transformer on the historical operation labels. Across three paired seeds, updating the larger encoder improved mean terminology classification from 55.3 to 56.3 correct out of 72 compared with keeping it frozen. Mean accepted programs fell from 127 to 126 out of 128. The smaller encoder showed no mean program gain either. The release keeps the original generators. These excerpts provide vocabulary supervision and lack paired design requests.

## Reproduce the comparisons

Supply the [seven pinned upstream originals](TRANSFER2.md) together in a folder. The regression runner verifies earlier result digests, runs fresh inference, reimports the transfer originals and evaluates the advanced and wording cases. A prior design score may be reused only for the same main case with identical graph and ordered parameter bindings. Questions, refusal controls, transfer cases and probes are checked again. Remove `--verify` and choose a fresh directory to write a new run.

```sh
mkdir -p runs
"$py" -m cadbench.bench7 --sources /path/to/seven-files --output results/gen7 --jobs 4 --verify
"$py" -m cadbench.wording7 --jobs 4 > runs/wording7.json
cmp runs/wording7.json results/gen7/wording7.json
"$py" -m cadbench.repair7_eval > runs/repair7.json
cmp runs/repair7.json results/gen7/repair7.json
"$py" -m cadbench.profile7
"$py" -m cadbench.example7 runs/examples7
"$py" scripts/occt-audit.py results/gen7/demo --output runs/audit7.json
"$py" scripts/gen7-report.py runs/results7.html
"$py" -m unittest discover
```

Open the offline results page to compare outcomes and inspect individual prompts. See [model training and refitting](WHOLE7.md), [human corpus reconstruction](HUMAN7.md), [repair criteria](REPAIR7.md), [historical scores](results/gen7/scores.jsonl) and [new prompt results](results/gen7/wording7.json). Timing depends on the machine. Repeated archive exports can differ in metadata.

## Next experiment

Collect independent descriptions before showing writers example wording. Annotate spans, units and cross-feature references even when the current grammar refuses the text. Hold out writers and layouts. Compare neural generation, explicit rules and the combined pipeline on these requests, including wrong direct returns and edit behavior, before committing to a larger training run.
