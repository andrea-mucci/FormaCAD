# FormaCAD Gen-16

Gen-16 adds two editable curved support profiles, learned relationship suggestions, a replayable editing conversation and local mesh preparation. Select `--mode gen16` explicitly. Sectioned plate prompts use the Gen-15 transformer. Other plate prose follows the earlier combined route. A separate deterministic reader handles arch supports.

[Curved geometry](CURVE16.md) · [Relationship model](RELATIONS16.md) · [Organic dataset](ORGANIC16.md) · [3MF inspection](INVENTORY16.md)

## Edit a curved support

Use the [project environment](README.md#run-locally) and configure [FreeCAD](FREECAD.md) for native export. Choose fresh output paths. Keep conversations and third-party files private.

```sh
umask 077
py=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m cadbench.chat16 start --prompt "$(cat examples/curve16.txt)" --output runs/start16.json
"$py" -m cadbench.chat16 say runs/start16.json \
  'use a flat bridge with radius 13 mm and link base to half wall plus 3 mm' \
  --output runs/bridge16.json
"$py" -m cadbench.chat16 say runs/bridge16.json 'increase wall by 2 mm' --output runs/thicker16.json
"$py" -m cadbench.chat16 review runs/thicker16.json --output runs/review16
```

Open runs/review16/review.html. The crown now has two tangent shoulders. Increasing the wall from 4 to 6 mm takes the linked foot thickness from 5 to 6 mm. Inspect the dimensions before running the export.

```sh
"$py" -m cadbench.chat16 export runs/thicker16.json --reviewed --output runs/native16
```

Open part.FCStd and change an independent dimension in the variable set. The export also contains CadQuery code, STEP and verification results. The support is a geometry example. Check loads, fit, material and print orientation separately.

## Resolve plate relationships

```sh
"$py" -m cadbench.cad_request propose "$(cat examples/gen15.txt)" --mode gen16 --output runs/plate16
"$py" -m cadbench.chat16 start --proposal runs/plate16/proposal.json --output runs/plate16.json
"$py" -m cadbench.chat16 say runs/plate16.json \
  'answer {"f2_diameter":"f1_diameter","f3_y":"f1_y"}' --output runs/linked16.json
"$py" -m cadbench.chat16 say runs/linked16.json 'move the first hole up by 2 mm' --output runs/moved16.json
"$py" -m cadbench.chat16 review runs/moved16.json --output runs/moved-review16
```

The second hole shares the first diameter and the window moves with the first hole. You can also answer one question at a time by naming a source such as `the first hole`, choosing `independent` or typing `use suggestion`. The offline plate review displays predictions beside the choices. Browser edits apply to the downloaded reviewed design. To continue the conversation with a choice, submit its answer in the chat session.

The ranker scores offered links, including nonadjacent sources and accidental equalities. It avoids cycles and preserves earlier answers. Until the user chooses an option, coincident literals remain independent and ambiguous references remain provisional. Inspect all suggestions with `show SESSION` before using `apply suggestions`. This command explicitly applies all outstanding multi-option predictions together. Single-option confirmations still need a separate reply. Suggestions are uncertain and may change edit behavior even when the shape looks identical.

## Conversation behavior

- Use `say SESSION 'instruction' --output NEW_SESSION` for each turn. Sessions retain the original proposal and a replay-checked event history. Earlier files stay available for branching.
- Finish required questions before editing. Resolve optional links before the first free edit, or use explicit link and unlink commands later. The first free edit retires the initial suggestions so they cannot overwrite subsequent changes.
- Use `increase it by 1 mm`, `unlink f2_diameter`, `link base to half wall plus 3 mm`, `use a semicircle`, `undo` or `redo`. Bare lengths in edit commands use mm. A named edit can contain up to eight changes separated by semicolons. The final solid must validate before any change takes effect.
- If an edit identifies multiple dimensions, name the intended one or say `cancel`. A refused turn preserves geometry and focus. It exits with code 2 after saving the refused state. Correct the instruction or resume from an earlier file before export.
- Conversations support sectioned plates and arches. Curves use circular arcs and straight sections. Language edits use bounded rules. Freeform sculpture, arbitrary spline generation and structural simulation remain future work.

## Reproduce the checks

| Public development check | Result |
|---|---|
| [Curved supports](results/gen16/curves.json) | 8 initial designs and 60 edits verified across reopened FreeCAD, CadQuery and STEP |
| [Scripted conversations](results/gen16/dialog.json) | 68 turns across 8 conversations, including 8 intentional refusals and 4 ambiguous edits |
| [Relationship assignments](results/gen16/relations.json) | 157 of 600 entire synthetic assignments matched, up from 106 for the first-option baseline |
| [Offline mesh preparation](results/gen16/organic.json) | 3 accepted fixtures reproduced exactly and 4 negative controls were quarantined |

```sh
"$py" -m cadbench.dialog16_eval
"$py" -m cadbench.organic16 benchmark
"$py" -m unittest tests.test_dialog16 tests.test_curve16 tests.test_relations16 tests.test_inventory16 tests.test_organic16
```

See each linked module guide for training and native rerun commands. The tests use generated examples and share vocabulary with development. They cannot establish independent human performance.

### Private paired benchmark

```sh
"$py" -m cadbench.bench16 --cards runs/local/raw/*.jsonl --output runs/local/all16.json
"$py" -m cadbench.bench16 --cards runs/local/raw/*.jsonl --edits runs/local/edits.json --output runs/local/fixed16.json
```

Use the [paired-card protocol](BENCH15.md). Each report includes prompts and must remain private. The default suite perturbs every independent dimension separately. An explicit edit file selects a fixed suite. Compare these four stages separately.

1. Gen-15 starting proposals.
2. Gen-16 conservative previews. The ranker supplies suggestions alongside the same editable starting graph.
3. The predicted experiment tries the ranker's multi-option suggestions before seeing the answer key. It can add incorrect links. The benchmark marks unconfirmed links as pending. Compare matched links against both the target and proposed counts.
4. The reference-assisted simulation uses known answers where the interface offers them. This tests recoverability. It does not measure unaided inference or a live conversation.

## Organic data

Use the [offline inventory](INVENTORY16.md) to inspect assemblies and slicer metadata and the [mesh builder](ORGANIC16.md) for reviewed STL or triangular OBJ sources. Keep creator credit, permissions, scale evidence and revisions with each asset. The tools never fetch a website or execute downloaded designs. Mesh preparation yields surface samples, normals and depth images. There is no organic shape generator in this release.
