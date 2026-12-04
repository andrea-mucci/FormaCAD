# Whole-design attention and editable relationships

Try the [interactive example](results/context/example/review.html). Lower the taller boss from 12 to 6 mm. Its pocket stays attached and becomes 6 mm deep. Increase the separate through-hole diameter and the pocket widens with it. Open the same part in [FreeCAD](results/context/demo/part.FCStd) or inspect its [CadQuery program](results/context/demo/part.py).

## Benchmark

Use `--mode context-ranked` for the eight supported comparisons and `--mode context` to exercise learned parent selection. Keep `--mode frame-cnn-checked` for the older placement tasks. The new transformer lost three historical designs that the CNN solved. Automatic routing remains unchanged.

| Method | Historical | Axis probe | New designs | Both in pair | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checked CNN | 604/616 | 16/16 | 0/64 | 0/32 | 620/696 |
| Checked clause transformer | 604/616 | 15/16 | 0/64 | 0/32 | 619/696 |
| Whole design with attention masked | 603/616 | 16/16 | 13/64 | 1/32 | 632/696 |
| Whole design with learned parent | 601/616 | 16/16 | 59/64 | 28/32 | 676/696 |
| Whole design with explicit ranking | 601/616 | 16/16 | 64/64 | 32/32 | 681/696 |

Across 2,236 nominal and edited states, the strongest configuration solved 97.8% of designs. The earlier models lack relative selector support. For the more direct attention comparison, masking communication dropped learned parent accuracy from 91/96 to 27/96. The selected model solved all 32 reserved wording cases and 27/32 four-boss cases. All five misses involved an incorrect attachment on a longer design. The explicit ranking control solved all 96 attachments. Seeds 613, 614 and 615 solved 60, 59 and 60 new designs respectively. The published model remains the one chosen on validation.

The combined suite includes historical development cases. The 64 new cases form 32 pairs. Each pair keeps the child instruction fixed and changes earlier operations so the correct parent changes. Half the designs use reserved attachment wording. The rest have four candidate bosses, beyond the two or three in the new training generator. All use familiar comparison words. Rejections count as failures. A pass requires the nominal shape and every requested edit.

The historical rerun reproduced both earlier models' nominal and edited outcomes on all 632 designs. The comparison reused 628 historical cases with matching requests and measurement bindings. It rebuilt the other four and all 64 new cases. The [data audit](results/context/data-check.json) independently constructed every new reference state through two routes using the OCCT kernel. The full comparison, including errors and review questions, is available in the standalone results explorer and [per-case records](results/context/scores.jsonl).

## Architecture and training

The [model](CONTEXT_MODEL.md) uses the previous clause CNN to identify measurements and produce one embedding per operation. Two transformer layers exchange information across the plate and all features. A learned pointer selects an earlier operation for each dependent cut. A second head adjusts operation, anchor and reflection predictions. The CAD compiler constructs and validates the editable solid.

The model has 93,052 parameters, including 43,136 newly trained parameters. Training ran locally on CPU for about 184 seconds across three seeds, using 6,500 training designs and 360 validation designs. Validation loss selected seed 614 at epoch 20. Each seed shared the frozen CNN. No external pretrained model or cloud compute was used.

The attention control masks communication between operations at inference. It retains normalization across the design and competition between possible parents. The ranking control keeps the same transformer corrections but selects a parent by explicitly comparing parsed measurements. See the [evaluation protocol](CONTEXT_EVAL.md), [data splits](CONTEXT_DATA.md) and [training record](results/context/training.json).

## What the parser understands

- In `--mode context`, use one clause per operation and explicit units. Name a plain boss by its position, height, diameter or order. Supported words are *leftmost, rightmost, tallest, shortest, widest, narrowest, earliest* and *latest*. Relative selection requires single, center-referenced bosses. Ties require an explicit reference. Written feature numbers in words still take precedence.
- Selection happens at the original dimensions. A later edit preserves the chosen feature ID, even if another boss becomes taller. Relative predictions require review. A disagreement with the independent nominal comparison produces a warning.
- To share dimensions, give both measurements the same initial value and finish with an explicit sentence such as “Link feature 4 diameter to feature 2 diameter.” Other sources include “parent height” and “plate thickness”. Count features from one, excluding stock. List links in target feature order. The target must initially be independent. The parser merges the named parameters, including downstream uses, and checks units and geometry. This syntax is deterministic. Reparenting manually leaves shared parameters in place, so review their assignments.
- `--mode context-ranked` uses explicit ranking for the parent. `--mode context-language` applies optional phrase rules before neural selection and asks for confirmation of rewrites. Automatic routing is unchanged.

The [link probes](results/context/links.json) passed 16 of 16 controlled designs, including all 64 nominal and edited solids. They combine two shared dimensions with learned attachments. FreeCAD and CadQuery reimports also preserved the example's links under three independent edits. A [direct OCCT audit](results/context/audit.json) verified four STEP states.

## Limits on generalization

The [transfer probes](results/context/transfer.json) compare exact editable requests. All 16 linked requests still matched after unit changes and after moving the stock clause last. Replacing the eight adjectives with a development set of longer descriptions led to 16 rejections.

A separate AI author supplied [16 additional phrases](results/context/independent-phrases.json) without seeing predictions or the optional normalization rules. The author knew the original selector vocabulary. Each phrase was tested in both feature orders on the same two-boss layout. The frozen parser recovered 2 of 32 graphs and rejected 30. With optional wording rules it recovered 10 and rejected 22. These are correlated language probes. They are excluded from the geometry table. No human requests were collected.

The next training target is learning referring expressions from varied descriptions, including ambiguity and requests for clarification. Hold out entire paraphrase families and part layouts, collect human descriptions and compare against explicit ranking again before increasing model size. Free-form program generation, arbitrary support planes and general algebraic constraints remain open.

## Run locally

Follow the [CPU environment](README.md) and [FreeCAD setup](FREECAD.md). From the project root, use fresh output folders.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'import json; print(json.load(open("results/context/example/proposal.json"))["prompt"])')
"$py" -m cadbench.cad_request propose "$prompt" --mode context --output runs/my-review
```

Inspect the generated review page and download the approved request. The following edits assume the example parameter names remain unchanged.

```sh
"$py" -m cadbench.cad_request export "$HOME/Downloads/reviewed.json" --output runs/my-part \
  --edit f2_diameter=9 --edit f1_height=6 --edit f1_x=-36
"$py" scripts/occt-audit.py runs/my-part --output runs/my-audit.json
"$py" -m cadbench.context_eval --verify --output results/context
"$py" -m cadbench.context_eval --jobs 6 --output runs/fresh-comparison
"$py" -m cadbench.context_links runs/link-checks.json
"$py" -m cadbench.context_transfer runs/transfer.json
"$py" scripts/context-report.py runs/results.html
"$py" scripts/context-data.py runs/data.zip
make test
```

The data archive contains the exact operation-level training and validation designs, evaluation inputs and hashes. The project archive includes all checkpoints. Retraining with `python -m cadbench.context` replaces the context weights and training record. Use a separate project copy to preserve the published comparison.
