# Broader language for edge offsets and reflection

The expanded parser reproduced the [editable four-hole example](results/relative/demo/part.FCStd) with the same dimensions, edge references and reflections. Its [interpretation](results/relative-plus/demo.json) has no warning. For geometry conventions, editable parameters and the first benchmark, see the [relative placement guide](RELATIVE.md).

## Paired shape results

Every match requires the intended geometry at the requested size and again when the original width and depth mentions are increased by 14 and 8 mm respectively. Each predicted edit follows the model’s interpretation of those mentions. A failed proposal remains in the denominator.

| Sample | First model | Expanded model | Expanded proposals without warnings |
|---|---:|---:|---:|
| Earlier field-order diagnostic | 36/36 | 36/36 | 32/36 |
| Earlier wording diagnostic | 0/36 | 36/36 | 27/36 |
| Separate AI author | 6/16 | 13/16 | 0/16 |

The earlier tests informed the new generator. It includes familiar constructions from the former wording test, so those gains measure targeted repair. The [additional 16 descriptions](results/relative-plus/fresh.jsonl) were prepared separately by another AI author familiar with the original grammar and prompts. The model developer opened them only after freezing the expanded weights. No complete normalized description occurs in fitting or validation. These are a small internal language check with separate target recipes. They provide no human evaluation or broad reliability guarantee.

**Review every proposal.** Fifteen of the 16 additional descriptions compiled. All 15 triggered warnings. In fresh02 the model swapped width and depth. In fresh12 it missed a reflection. In fresh09 the proposed opening failed the stock containment check. An unfamiliar word or a low selected score can trigger a warning even on a correct shape.

The [paired records](results/relative-plus/scores.jsonl) retain both predictions, rejected cases and geometry comparisons. The [summary](results/relative-plus/summary.json) includes compilation and warning counts. The evaluator reuses the original model’s stored comparisons on the earlier diagnostics. It checks both models on the additional descriptions and the expanded model on both earlier sets. Target construction uses the driven sketch and independent Boolean cuts with analytical volume checks. Only the shared native demonstration additionally has FreeCAD reopen evidence. These paths share OCCT.

## Training and replay

The expanded generator adds 8,000 fitting and 600 validation requests, bringing the totals to 11,200 and 920. It varies measurement order, wording for stock and hole dimensions, descriptions of the reference edge, signed center displacements and ways of describing mirrored positions. Both versions use the same convolutional architecture and one-to-one measurement assignment. The broader vocabulary increases the parameter count to 23,056. The network started from random weights. Seed 251, two CPU threads and 16 epochs took 27.36 seconds. Validation selected epoch 16. See the [training record](results/relative-plus/training.json).

For the expanded model call `cadbench.relative_plus.load().inspect(prompt)`. For the original frozen model use `cadbench.relative.load().inspect(prompt)`. Both return the same structured schema for the editable compiler. Run these commands from the project directory after [setup](README.md).

```sh
.venv/bin/python -m unittest tests.test_relative tests.test_relative_plus -v
.venv/bin/python -m cadbench.relative_plus_eval --replay
.venv/bin/python -m cadbench.relative_plus --output runs/new-relative-plus
.venv/bin/python -m cadbench.relative_plus_eval --run runs/new-relative-plus --jobs 2
```

Replay checks saved decisions and errors on all 88 requests using the distributed weights. Full evaluation requires the original checkpoint and reference records. The local trainer writes its new weights as relative.pt inside the chosen run folder. The distributed expanded copy is weights/relative-plus.pt.
