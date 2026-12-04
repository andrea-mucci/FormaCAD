# FormaCAD Gen-13

A design can now start incomplete. Give the dimensions you know, answer questions about the missing ones, inspect the proposed geometry, then edit it. If a change is impossible, you can hold the requested dimension fixed and see what else would have to move.

[Reader and training](MODEL13.md) · [Human language and attribution](HUMAN13.md) · [Repair search](REPAIR13.md) · [Benchmark records](results/gen13)

## What improved

| Evaluation | Gen-12 | Gen-13 |
|---|---:|---:|
| [Historical tasks](results/gen13/summary.json) | 1,231/1,249 | 1,231/1,249 |
| [Earlier language tasks, including controls](results/gen13/wording.json) | 353/372 | 355/372 |
| [New descriptions with dimension names first](results/gen13/language_combined.json) | 8/60 | 59/60 |
| Same designs with reordered stock and mixed phrasing | 0/60 | 0/60 |
| Concise engineering notes | 3/4 | 4/4 |
| Conversational versions of those notes | 0/4 | 0/4 |
| Invalid new controls correctly refused | 60/60 | 60/60 |

On the 128 new valid descriptions, the combined system verified **63**, up from **11**. It refused the other 65. Of the 63 successes, 52 selected the new reader, ten selected Gen-12 and one used the explicit grammar. Neither system made an incorrect direct proposal on these new cases. This is strong evidence of sensitivity to word order. The new descriptions were generated or written by an assistant.

On the earlier wording suite the two gains both came from explicit parsing. Gen-13 verified 264 designs and correctly handled 91 controls. All 1,249 historical decisions were rescored, with no gains or losses. Three incorrect direct proposals remain among the 696 historical design requests. Inspect intent before exporting. The [14 separate development checks](results/gen13/check.json) passed.

The tests answer different questions. A historical pass may mean a correct refusal. A language design passes only with the expected named graph and matching nominal and edited solids. Invalid controls pass when the system refuses or asks. The paired prompts share layouts. Avoid pooling the rows into an overall accuracy.

* **Historical user language.** A separate 100,953-parameter classifier trained on 443 measurements in 294 attributable questions from 253 accounts. Labels are AI annotations. On 142 mentions from other writers, it identified 125 roles correctly, versus 118 for nearest keyword. It suggested 106 specific questions and 102 matched the annotated role. The writer bootstrap interval for the accuracy gain includes zero. On Blender, both methods got 82/92. These tests start from located measurements. No new participant design submissions were available.
* **Design language.** The 280,396-parameter reader trained from scratch on 4,096 synthetic examples. It normalizes wording while preserving character offsets, predicts feature and reference assignments, and uses constrained decoding. The combined system also checks explicit syntax, runs earlier readers, compares candidates and verifies solids. Use the isolated reader scores to judge the network. Free conversation remains difficult.
* **Clarification.** In [19 previous incomplete descriptions](results/gen13/clarify.json), the test supplied answers from the known targets. Six bare answers could mean either a length or a feature number. Treating them as lengths recovered [13/19](results/gen13/clarify_numeric.json). Asking the six follow-ups and supplying the intended links recovered **19/19** exact graphs and edited solids. These are assisted development cases with scripted replies. No user study was run.
* **Geometry correction.** Searching two permitted dimensions found alternatives in **32/36** synthetic cases, versus **19/36** for one. The nearest choices agreed with exhaustive enumeration in all 36 cases, including four empty grids. Only two cases kept the primary target among the nearest ties. Set the primary tolerance to zero when it must stay exact. The new search is deterministic. The learned single-dimension ordering remains available through `/predict-fit`.
* **Complex operations.** All **12/12** scripted pattern cases matched flat references before and after changing pitch and size. The nine-feature plate has seven fully constrained native sketches. Four STEP files passed [direct OCCT checks](results/gen13/audit.json). Reimporting the FreeCAD document reproduced all four states. The separate loft and sweep passed another 20 reimport comparisons. Geometry validity alone says nothing about fit, material strength or print settings.

## Try the plate conversation

Follow [local setup](README.md#run-locally) and run the command in the README. The [example prompt](cadbench/example13.py) leaves the counterbore depth, X spacing and last boss diameter open. Answer one question per line.

```text
3 mm
5 cm
same as feature 7
```

Open the generated review page. Confirm the six counterbores, slot and bosses. Type `accept` only if the unchanged proposal matches the intent. For a browser edit, download the reviewed JSON and start with `--reviewed FILE`. Now try the following changes.

```text
set feature 1 depth to 12 mm
/fit-pair thickness 0 3 0.5
```

The first edit would break through the 10 mm plate. The search holds depth at 12 mm and tries thickness within 3 mm in 0.5 mm steps. It proposes 12.5 mm stock. The remaining 0.5 mm floor is a geometric consequence of this grid. Check suitability before accepting. To reproduce the saved example, enter the following.

```text
/apply 1
/save
/quit
```

The change propagates to all six recesses. `undo` restores both independent dimensions together. Use `/fields` to see current keys and `set parameter f1_pitch_x to 46 mm` to edit spacing. Try `/dimensions My wall is 3 mm thick and the bore is 8 mm across` for suggested questions. No suggestion automatically changes the part.

If the initial request fails, the chat saves the unresolved wording and suggests measurement questions where possible. Enter a complete replacement description. Earlier guesses do not carry over. Use `--long-weights PATH` with `--prompt` to try a private Gen-13 fit.

Each draft snapshot records the original prompt and resolved replies. Invalid answers leave the current question open. Use `undo` while answering, or `--draft FILE` with a fresh output directory to replay a snapshot. After approval, use `--resume FILE` with a saved session. If multiple interpretations survive, choose one by number and review it. Keep private prompts, sessions and weights outside version control.

Export the saved request with `cadbench.cad_request export`, or reproduce the complete example in a fresh directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
"$py" -m cadbench.cad_request export runs/my-chat13/chat/turn-002/request.json --output runs/export13
"$py" -m cadbench.example13 runs/example13 --native
"$py" scripts/occt-audit.py runs/example13/native --output runs/audit13.json
```

[FreeCAD](results/gen13/demo/native/part.FCStd) · [CadQuery](results/gen13/demo/native/part.py) · [STEP](results/gen13/demo/native/part.step) · [Repair evidence](results/gen13/demo/search.json)

## Supported descriptions

The explicit plate reader consumes a stock sentence and complete feature clauses. For example, try `Plate 120 x 70 x 8 mm. Counterbore at (-40,-15) diameter 5 mouth 10 depth 3 repeat 3 along X pitch 40 repeat 2 along Y pitch 30.` Use `?` or omit a named size to ask for it in chat. A stock unit applies to the three stock numbers. Feature lengths default to mm unless marked. A blank with a declared unit retains it. Coordinates are relative to the plate centre.

Supported names include hole, pocket, boss, square, window, horizontal slot, vertical slot, counterbore, countersink (90° included), bored boss and recessed boss. Specify X and Y or use a coordinate pair. Deferred `Set feature N FIELD VALUE` clauses fill omitted fields. Use `same as feature N` or, for coordinates, `opposite of feature N`. Counts include the original. Copies advance in positive X then positive Y. Each copy has live affine links to source dimensions and pitch. Changing the count requires rebuilding the pattern. Limits are 16 expanded features and 64 total dimensions. The solver rejects overlaps and unsupported placements. Advanced free-form placement prediction remains open.

For one proposal use `cadbench.cad_request propose "$prompt" --mode gen13 --output runs/proposal13` on a complete description. Automatic mode stays unchanged. The explicit grammar gets priority only when it consumes the clauses. Other wording goes to the combined readers. An early prototype routed on parentheses alone and lost 46 previously passing language cases. The published comparison reruns the corrected routing. Use `--mode gen13-whole` to isolate the four-to-eight-feature reader. Both modes accept `--long-weights PATH`.

To inspect a successful neural prediction, open the [worked reader example](results/gen13/reader/review.html) locally. Select a dimension to see the original wording, which operation owns it and where a shared value came from. The displayed scores are model preferences. Recreate the page with the following commands.

```sh
text=$("$py" -c 'import json; print(json.load(open("results/gen13/reader/proposal.json"))["prompt"])')
"$py" -m cadbench.cad_request propose "$text" --mode gen13 --output runs/reader13
```

## Standalone spatial parts

These two commands accept bounded descriptions. They are independent of the plate conversation. Dimensions are in mm. Run in a fresh directory for each part.

```sh
"$py" -m cadbench.spatial13 'Loft diameters 42, 32 and 18 mm with rises 14 and 9 mm' --output runs/loft13
"$py" -m cadbench.spatial13 'Sweep a 4 mm diameter circle up 30 mm, bending 5 mm along X' --output runs/sweep13
```

The [ruled loft](results/gen13/loft/verification.json) joins three coaxial circular sections and is compared with fused frusta. The [sweep](results/gen13/sweep/verification.json) follows an interpolating XZ spline through the origin, one fifth of the bend at half height, and the requested endpoint. Its reference builds a world-coordinate rail and shares OCCT's sweep machinery. Both paths emit restricted CadQuery source, convert it to a native graph, and reimport both outputs after changing each independent parameter by 5% in turn. Open `converted/00000/native/part.FCStd` or `converted/00000/part.py` after verification.

## Reproduce the benchmarks

Use the environment above and the [seven historical transfer files](TRANSFER2.md). The history run recomputes Gen-13 decisions and compares against pinned Gen-12 records. Use a fresh cache when dependencies change. The language comparison likewise reads the published Gen-12 baseline. The new paired language suite reruns both versions. See the separate guides for refitting the models, licenses and exact evaluation splits.

```sh
mkdir -p runs
"$py" -m cadbench.bench13 --sources /path/to/seven-files --jobs 6 --cache runs/cache13 --output results/gen13 --verify
"$py" -m cadbench.wording13 --jobs 3 > runs/wording13.json
"$py" -m cadbench.scaling13_combined --jobs 2 > runs/combined13.json
"$py" -m cadbench.clarify13_eval --jobs 2 > runs/clarify13.json
"$py" -m cadbench.clarify13_eval --numeric-only --jobs 2 > runs/numeric13.json
"$py" -m cadbench.repair13_eval --jobs 2 --out runs/repair13.json
"$py" scripts/gen13-report.py runs/results13.html
"$py" -m unittest discover
```

The next priority is independent, consented descriptions paired with editable targets and real clarification replies. Hold out both writers and design families. Track incorrect direct proposals alongside coverage before increasing model size.
