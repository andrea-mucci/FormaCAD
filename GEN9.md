# FormaCAD Gen-9

A request can introduce a hole, a window and a boss, then say which dimensions should change together. The [Gen-9 reader](MODEL9.md) predicts which feature owns each field and which earlier feature supplies a linked value. The editable graph preserves that distinction when the original dimensions happen to be equal.

## Try the example

Use [local setup](README.md#run-locally) and the [FreeCAD setup](FREECAD.md) for native export. Run these commands from the repository root with fresh output directories.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.example9 import PART; print(PART)')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen9 --output runs/my-gen9
```

Open the generated review page. Expand **Check how the model read your words** and select the window's Y field. The table shows the model's scores for the owner and source. Check marks show the assignments used in the program. The compiler can override a raw preference when a field is unavailable or already assigned. These scores describe the original prediction and are uncalibrated.

Change the hole's Y coordinate to −12 mm. The window moves to −12 mm and the boss moves to +12 mm. Changing the hole diameter also changes the boss diameter. Check the preview and download the reviewed JSON. Substitute its path below.

```sh
"$py" -m cadbench.cad_request export /path/to/reviewed.json --edit f1_y=-12 --output runs/my-export9
```

Download the [offline editor](results/gen9/linked/review.html), [FreeCAD part](results/gen9/demo/part.FCStd), [CadQuery program](results/gen9/demo/part.py) or [STEP solid](results/gen9/demo/part.step). The [OCCT audit](results/gen9/audit.json) covers the original and three edits. Tests reimport both editable formats and compare their geometry against the intended program.

## How the readers work together

* `gen9-whole` isolates the new 99,020-parameter reader. It learns token roles, field owners, reference sources and signs. A constrained assignment step enforces one value per required field. Numeric values are copied and converted deterministically.
* `gen9` also runs earlier readers. Fully specified Gen-7 programs retain priority. Identical named graphs share one review and preserve the earlier route. Distinct surviving graphs can trigger clarification. Check the selected route and any alternative readings. The automatic default is unchanged.
* The new reader supports two or three through holes, rectangular through windows, round pockets or cylindrical bosses on a centered plate. Name each feature in design order. A later phrase can assign an earlier field. Links can copy a corresponding field from an earlier feature or reverse a coordinate. Use ordinals for repeated names. Advanced patterns, finishes and attachments still depend on earlier routes. Always review the proposed design.

## Results

| Evaluation | Gen-8 | Gen-9 reader alone | Combined Gen-9 |
|---|---:|---:|---:|
| New conversational descriptions | 1/10 | 5/10 | 5/10 |
| New descriptions with later assignments | 0/10 | 5/10 | 5/10 |
| New labelled descriptions | 8/10 | 10/10 | 8/10 |
| New descriptions with a changed source | 0/4 | 2/4 | 2/4 |
| **All new valid descriptions** | **9/34** | **22/34** | **20/34** |
| Correct live links among all expected links | 14/46 | 31/46 | 31/46 |
| New controls blocked | 20/20 | 20/20 | 20/20 |
| Valid original verified and altered control blocked | 6/20 | 13/20 | 12/20 |
| Both possible sources verified after editing | 0/4 | 2/4 | 2/4 |
| Earlier Gen-8 wording examples | 16/24 | 18/24 | 20/24 |
| Earlier Gen-7 wording examples | 9/12 | 10/12 | 10/12 |
| Earlier synthetic multi-feature examples | 128/128 | 37/128 | 128/128 |

All eleven additional verified designs came from the new reader. The combined pipeline asked for clarification on two labelled requests that the isolated reader solved directly. It refused twelve other valid requests. It made no incorrect direct proposals on the 240 wording cases. Among the new controls it refused nineteen and asked one blocking question. The paired rows reuse the original cases.

Each verified design must match the named editable graph and reference solids before and after editing. All 31 links returned on the new valid descriptions had the expected owner, source, sign and offset. Fifteen expected links were missed. In the four changed-source pairs the two expected designs initially look identical. Only an edit distinguishes their behavior.

The [wording comparison](WORDING9.md) separates proposals, refusals and blocking questions. Its new descriptions were written by an AI evaluator before it inspected the reader. They share ten layouts. Treat these as small, correlated tests of wording and reference changes. No new prompt or exact graph repeated a public training example. All 34 valid descriptions used familiar operation orders, and 26 reused a graph structure with different dimensions. No independent volunteer benchmark is available.

The [historical rerun](results/gen9/summary.json) recomputed all 1,249 cases. Both versions passed 1,231 under the individual suite criteria. Every recorded outcome and selected route matched Gen-8. The earlier readers handled these cases. All seven transfer designs and all [14 development checks](results/gen9/check.json) passed.

In the 696 historical design requests, the pipeline returned 666 correct direct proposals and **three incorrect direct proposals**. It asked 23 questions and declined four requests. Including correct provisional interpretations raises the match count to 687. Review the proposed graph and test an edit before relying on a design.

## Training and validation

The [corpus audit](results/gen9/corpus.json) reconstructed all 6,400 annotated graphs and validated every nominal solid. Of these, 4,407 contain live links and 3,390 have assignments that return to an earlier feature. The audit can reuse a successful nominal build for an identical graph within a local run. The reproduction command rebuilds every graph. It does not establish printability or guarantee that every edit succeeds.

The reader trained from scratch for eight epochs on three CPU threads in about 2½ minutes. A second fit reproduced the checkpoint byte for byte. No paid GPU was used. All released reader examples are synthetic. Human-authored technical passages supply a separate experiment below.

## What did attention contribute?

| Diagnostic | Nearest compatible feature | Both signals | Without content | Without proximity |
|---|---:|---:|---:|---:|
| Correct feature owner | 4,033/5,157 | 5,109/5,157 | 4,020/5,157 | 4,392/5,157 |
| Owner of a late field | 207/868 | 866/868 | 214/868 | 863/868 |
| Correct reference source | 644/768 | 764/768 | 670/768 | 725/768 |
| Source with several eligible predecessors | 100/224 | 220/224 | 197/224 | 192/224 |
| Owner, source and sign all correct | — | 755/768 | 600/768 | 674/768 |

The contextual attention term made the largest difference on late fields. Both terms helped distinguish multiple eligible sources. A high score here leaves open whether the reader detects the right field in unfamiliar prose.

The [pointer diagnostic](results/gen9/pointers.json) supplies the correct operation anchors on 512 additional synthetic examples. It excludes graph and encoded-input duplicates from training. It measures raw choices at annotated field positions, before assignment constraints. A late field appears after another feature was introduced. The multiple-source subset requires at least two earlier features with the right field. The proximity baseline chooses the nearest compatible owner and the latest compatible predecessor of the true owner. The neural scores use unrestricted maxima. This diagnostic isolates parts of the model and overstates what is known at inference.

The [removal experiment](results/gen9/study.json) zeroes either the contextual query or the learned distance and mention scores in a temporary copy. The rest of the decoder stays fixed. On the 34 new valid prompts, the standalone reader recovered 22 exact graphs before solid validation. Removing content reduced that to 18. Removing proximity reduced it to 12. This measures sensitivity at inference. A separately trained smaller model could behave differently.

## Human-authored data

The [historical adviser](HUMAN9.md) trained on 233 attributed CadQuery and OCCT passages. The held-out set has 98 passages including FreeCAD text. The expanded model classified 84 correctly, compared with 81 for the default. Both offered 62 correct hints, but incorrect suggestions rose from five to seven. The expanded adviser remains optional through `--intent-weights weights/human9.pt`. Attribution comes from upstream records. These passages have operation labels and lack paired editable user requests.

**Training the shared encoder on historical terminology reduced graph recovery.** Across three paired seeds, updating the encoder improved mean terminology classification from 58.7 to 62.3 correct out of 98. Exact standalone graphs fell from 88 to 80 out of 198 valid wording cases, measured before solid validation. On the 34 new valid requests alone, the count fell from 22 to a mean of 19.3. The release therefore keeps the original reader. No volunteer request and graph pairs were available.

For the transfer experiment we fit a spelling adapter and a nine-class operation head over a copy of the reader. Each word combines an existing embedding, where available, with projected character fragments. We average the contextual states over non-padding tokens. The three paired seeds use the same split, eight epochs, batches of 24 and AdamW. The adapter and classifier use a learning rate of 0.004. The updated condition also trains the transformer encoder at 0.00015. We discard the auxiliary layers before measuring graph recovery with the original decoder. This tests transfer through the shared encoder only. Neither the held-out passages nor the wording prompts participate in optimization.

The [diagram collection tool](cadbench/cards9.py) generates offline assignments with validated geometry, explicit edit relationships and a blank description field. It assigns separate operation orders to the training and evaluation groups. These are elicitation materials. An original contribution requires a writer’s own description and consent.

The [private workflow](HUMAN9.md) supports reviewed annotations beyond contiguous feature descriptions. Collect original wording with the [consent form](scripts/human7.html), then use the [annotation editor](scripts/annotate8.html) to mark each operation, number, unit and link. Keep evaluation writers, layout families and operation orders separate. The private comparison checks original and edited geometry, exact links and per-writer performance. No one was contacted and no private records are included. Use `--mode gen9-whole --reference-weights PATH` to test a private reader.

## Reproduce the release

Use the source setup in [HUMAN9.md](HUMAN9.md) for the pinned historical repositories and the [seven transfer originals](TRANSFER2.md) for the earlier regression. The historical runner checks the Gen-8 baseline digest, reimports the transfer sources and scores fresh predictions without reusing previous scores. Different suites retain their own graph, geometry or clarification criteria.

```sh
mkdir -p runs
"$py" -m cadbench.model9_train --output runs/refit9.pt
"$py" -m cadbench.corpus9 --jobs 4 > runs/corpus9.json
"$py" -m cadbench.pointers9 > runs/pointers9.json
"$py" -m cadbench.wording9 --jobs 3 > runs/wording9.json
"$py" -m cadbench.study9 /path/to/cadquery --freecad /path/to/freecad --occt /path/to/occt > runs/study9.json
for name in corpus pointers wording study; do
    file=$name
    if [ "$name" = wording ]; then file=wording9; fi
    cmp "runs/${name}9.json" "results/gen9/$file.json"
done
"$py" -m cadbench.bench9 --sources /path/to/seven-files --jobs 8 --output results/gen9 --verify
"$py" -m cadbench.example9 runs/examples9
"$py" scripts/occt-audit.py results/gen9/demo --output runs/audit9.json
"$py" scripts/gen9-report.py runs/results9.html
"$py" -m unittest discover
```

The comparisons use the published checkpoint. The training command writes an independent copy. The offline explorer verifies the checkpoint digests and links individual results to their prompts.

## Next experiment

Collect original descriptions from independent writers before increasing model size. Include repeated feature types, references after intervening instructions, and dimensions expressed in different units. Keep a separate writer and layout evaluation group. Compare the current reader with a private refit on the same requests. Track exact edited designs, wrong direct proposals, recovered links and per-writer performance. A high score with supplied anchors still leaves operation detection and field extraction as potential bottlenecks.
