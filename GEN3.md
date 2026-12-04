# FormaCAD Gen-3

Gen-3 adds learned operation boundaries, neural multi-source dimension expressions and a retrained sharing translator to the existing [typed operation generator](OPS2.md). The system remains modular. It runs locally and requires review before export.

## Try it

Follow [local setup](README.md#run-locally) and the [FreeCAD instructions](FREECAD.md). Run from the repository root, using fresh output directories.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
"$py" -m cadbench.cad_request propose \
  "Plate 120 × 80 × 8 mm and drill a through hole at (10, -12) mm diameter 5 mm." \
  --mode gen3 --output runs/hole
"$py" -m cadbench.example3 runs/linked
"$py" scripts/occt-audit.py runs/linked/demo --output runs/linked/audit.json
```

Open `runs/linked/example/review.html`. The [example proposal](results/gen3/example/proposal.json) contains five predicted operation segments and four neural formulas. Move the first boss from −48 to −40 mm. The hole follows the midpoint to X = 4 mm. Raising the first boss from 12 to 14 mm increases the hole diameter to 8 mm, the pocket diameter to 7 mm and its depth to 10 mm. Check the dimensions, confirm the review and save the request. Export your edited file with `"$py" -m cadbench.cad_request export path/to/reviewed.json --output runs/edited`.

The supplied [FreeCAD document](results/gen3/demo/part.FCStd) and [CadQuery program](results/gen3/demo/part.py) retain the dependencies. Tests reimport both and compare their solids at nominal dimensions and five edited states. The [OCCT audit](results/gen3/audit.json) checks all six STEP files. Solid agreement cannot establish fit, print quality or user intent.

## How inference works

1. Supply one rectangular plate and one to sixteen supported feature groups. Keep the nominal dimensions explicit, including derived ones. Units on each measurement are safest. The normalizer also recognizes stock triples, signed coordinate pairs with a shared unit and labelled lengths following a leading declaration such as “All dimensions in mm.”
2. The [segmenter](SEGMENT3.md) scores candidate starts with contextual convolutions. Dynamic programming selects a partition with three to six measurement mentions per group. It preserves the numeric sequence. This enables joined instructions and descriptions spread across sentences.
3. The existing whole-design transformer and recurrent decoder emit typed operations. The model copies measurements, predicts roles and selects references under grammar and geometry constraints. Its supported feature vocabulary is unchanged.
4. Append relationships as separate sentences in target order. Use explicit references such as “feature 3 diameter”, “plate thickness” or “parent height”. A recognizer identifies named dimensions and literal quantities. The [neural formula translator](FORMULA3.md) predicts target, signed source coefficients and offset roles. It copies explicit numeric factors. The graph compiler checks units, earlier references and nominal consistency. Weighted sums can chain through other dimensions. Nonlinear expressions and arbitrary sketch constraints remain outside scope.
5. Single-source links use a separately fine-tuned transformer. Earlier translators can retry rejected single-source instructions in both modes. Comparative parent descriptions still use the previous selector system. Inspect the method on each returned link.

Use **gen3** for reviewed proposals. It compares the segmented interpretation with Gen-2. The segmented path can use the earlier operation parser or explicit formula grammar when necessary. On a disagreement between pipelines it selects Gen-2 and shows the alternative. The proposal records the selected pipeline separately from the operation route. A rejected instruction can prevent the entire design from being returned.

Use **gen3-strict** to require learned segmentation, generated operations and neural multi-source expressions. Both modes still use lexical recognition, constrained search and executable checks. The CLI default remains unchanged. Neither mode plans arbitrary missing operations or supports unrestricted CAD code.

## Measured results

The [new challenge](BLIND3.md) was frozen by a separate AI author before model inspection. It covers eight layouts, each with four valid descriptions and one invalid dependency. The models saw only the prompt. Success requires the intended graph, ordered measurement bindings and all edited solids. Independent calculations supplied 26 reference states. These are paired synthetic measurements with shared CAD vocabulary.

| New challenge | Gen-2 hybrid | Gen-3 strict | Gen-3 hybrid |
|---|---:|---:|---:|
| Separate operations and controlled formulas | 8/8 | 8/8 | 8/8 |
| Joined operations | 2/8 | 5/8 | 5/8 |
| Conversational formulas | 0/8 | 5/8 | 5/8 |
| Both changes | 0/8 | 4/8 | 4/8 |
| All valid prompts | 10/32 | 22/32 | 22/32 |
| Invalid prompts rejected | 8/8 | 8/8 | 8/8 |

Both Gen-3 modes rejected the ten remaining valid prompts. Neither returned a wrong proposal on this small challenge. The [component probes](results/gen3/blind-diagnostic.json) isolated three joined descriptions with incorrect grouping and three conversational formula failures when given correct operations. Failures overlap. One ambiguity guard also rejects an ordinary use of “either”. The challenge remains frozen for regression testing.

### Earlier designs and language

| Fixed evaluation | Gen-2 hybrid | Gen-3 strict | Gen-3 hybrid |
|---|---:|---:|---:|
| Historical designs | 685/696 | 567/696 | 685/696 |
| Earlier language prompts | 212/240 | 208/240 | 212/240 |
| Earlier operation descriptions | 31/32 | 19/32 | 31/32 |
| Sharing instructions | 20/32 | 20/32 | 20/32 |
| Single-source formulas | 32/32 | 32/32 | 32/32 |
| Invalid instructions rejected | 10/10 | 10/10 | 10/10 |
| Multi-source formulas | 24/24 | 24/24 | 24/24 |
| Published CAD examples | 6/7 | 6/7 | 6/7 |

**Keep hybrid enabled for reviewed work.** Strict regressed substantially on historical inputs. The [diagnostic](results/gen3/regression.json) compares the two strict versions. Gen-3 lost 121 previous passes and gained three. In 91 of the losses, the learned partition changed the number of measurements assigned to operations. Equal counts alone cannot establish correct boundaries. The diagnostic records association and does not isolate every cause.

Hybrid selected the segmented pipeline on 569 historical prompts. It recovered 121 strict failures, rejected five prompts and returned six incorrect designs. Its total matched Gen-2 hybrid with one gain and one loss. It solved a mirrored hole placement but rejected a valid reflection described as “either side”. The [full results](results/gen3/summary.json) separate fallback usage, rejections and returned errors. The new sharing translator improved standalone translation without increasing passes on the earlier end-to-end sharing suite.

The [comparison runner](cadbench/bench3.py) reuses the [Gen-2 scoring protocol](BENCH2.md), regenerates predictions for all three parsers and rebuilds reference geometry, sharing equivalent checks within a case or layout. It checks every baseline decision and outcome against the released evidence. A correct rejection counts only on invalid tasks. The [multi-source evaluation](results/gen3/linear.json) separately requires exact requests against independently rebuilt reference graphs covering 144 states. Strict generated all 96 relationship occurrences neurally. The [transfer test](TRANSFER2.md) uses seven pinned existing CAD examples and authored prompts, including one unsupported filleted design.

### Component experiments

| Component | Training rows | Validation | Separate test | Result |
|---|---:|---:|---:|---|
| Boundary tagger, 25,825 parameters | 6,000 | 455 | 455 | 414 exact clause lists and 449 correct measurement groupings |
| Formula tagger, 30,655 parameters | 14,400 | 900 | 900 | 881 exact, 19 rejected |
| Sharing translator, 1,121,895 parameters | 9,400 | 600 | 300 | 249 exact, 49 rejected, 2 wrong |

The [single-token segmentation control](results/gen3/segment-control.json) recovered 322 exact clause lists with the same search. The formula test holds out wording while retaining related arithmetic patterns. The [sharing comparison](results/gen3/sharing.json) gave the previous translator 155 exact, 132 rejected and 13 wrong on the same 300 instructions. Sharing training mixes 4,200 new directions and possessives with 5,200 replay examples. Validation selects checkpoints. Training used local CPU resources and incurred no cloud charges. These component scores measure different tasks and should not be pooled.

## Reproduce

```sh
"$py" scripts/gen3-report.py runs/explorer.html
"$py" scripts/gen3-data.py runs/gen3-data.zip
"$py" -m cadbench.bench3 --verify --output results/gen3 --jobs 4
"$py" -m cadbench.bench3 --output runs/comparison --jobs 4
"$py" -m cadbench.regression3 results/gen3 runs/regression.json
"$py" -m cadbench.blind3 runs/blind.json
"$py" -m cadbench.blind3_diagnostic runs/diagnostic.json
"$py" -m cadbench.edits3 --output runs/edits
"$py" -m cadbench.sharing3_eval runs/sharing.json
"$py" -m cadbench.segment3 --verify
```

The explorer runs offline and replays stored generated proposals. The data export verifies all nine train, validation and test split hashes and separates evaluation inputs. The comparison verification regenerates decisions and checks hashes and totals. The fresh comparison also reruns geometry. For the optional upstream transfer check, add `--sources path/to/originals` to the edits command using the files listed in [the source manifest](cadbench/transfer2_sources.json). Third-party originals are excluded.

Retrain in a separate checkout because training replaces the released checkpoints and component metrics. Earlier weights are required. Rebuild dependent reports after changing models.

```sh
"$py" -m cadbench.segment3 --epochs 7
"$py" -m cadbench.formula3
"$py" -m cadbench.links3
```

## Next experiment

Evaluate several plausible segmentations against operation and graph validity. Ask a targeted clarification when plausible results differ. Collect fresh human descriptions with missing or ambiguous references and hold out entire layout families. Track incorrect accepted designs alongside coverage before increasing model size.
