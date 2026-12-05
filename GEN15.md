# FormaCAD Gen-15

Gen-15 reads a plate specification written in labelled sections. It proposes an editable design, shows which words supplied each dimension and lets the reviewer resolve relationships before export. Select it explicitly with `--mode gen15`. Prose outside the section format uses the previous combined reader.

[Model and training](MODEL15.md) · [Private benchmarks](BENCH15.md) · [Curved and sculpted forms roadmap](COMPLEX_FORMS.md)

## Try a complete review

Use the [local environment](README.md#run-locally) and fresh output directories. The [example](examples/gen15.txt) has a pair of bores and a window. Two choices affect later edits. Should the second bore track the first diameter? Which bore sets the vertical position of the window?

```sh
py=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m cadbench.cad_request propose "$(cat examples/gen15.txt)" --mode gen15 --output runs/draft15
"$py" -m cadbench.cad_request clarify runs/draft15/proposal.json \
  --answers '{"f2_diameter":"f1_diameter","f3_y":"f1_y"}' --output runs/resolved15
```

Open the first folder's review.html to inspect the provisional interpretation. Required questions block download. The optional panel lets you connect coincident measurements in either direction. Choosing an answer prepares JSON. Apply it with the clarify command, then inspect the new review. You can answer in several turns. The saved rankings support replay offline, including proposals produced with local weights.

Open the resolved review, check the feature tree and confirm the design. Save the downloaded reviewed.json in runs. Export with FreeCAD available.

```sh
"$py" -m cadbench.cad_request export runs/reviewed.json --edit f1_y=-11 --edit f1_diameter=8 --output runs/native15
```

The output includes editable FreeCAD and CadQuery files, STEP solids and geometry checks. A raw API proposal exposes the provisional request so it can be scored. Applications must check pending questions and require review before using it.

## What is learned

A new 56,120-parameter transformer shares representations across operation, multiplicity and source selection. It works alongside earlier models. This milestone leaves the Gen-14 long-program weights unchanged. It does not implement unrestricted text-to-solid generation.

- Write a plate heading and labelled width, depth and thickness. Plate length is accepted as depth. Use one field per line with mm or cm. Positions use the plate center.
- Give one or two positions per heading, up to eight instances. Supported profiles include bosses, through bores, blind circular pockets, rectangular through openings and horizontal or vertical rounded slots. The reader checks group predictions against the number of positions.
- Use direct equality to an earlier compatible field. The model ranks eligible sources. Explicit family and ordinal evidence constrain the result. Ambiguity or disagreement triggers review. Equal literal values stay separate by default. A shared group size prompts a choice about future edits. Cycles fail validation.
- Label parsing, unit conversion, profile checks, geometry compilation and question generation are deterministic. The model can miss unfamiliar words or misread intent. A valid preview only establishes the current solid. Check edits on dimensions that matter.

## Public checks

The [synthetic neural evaluation](results/gen15/sections.json) scores 512 generated rows. The pointer selected 1,527 of 1,536 targets from supplied candidate sets. On a separate [geometry exercise](results/gen15/geometry.json), all 12 generated layouts matched the requested graph and initial solid, and all 36 edit checks passed without answers. These are controlled development examples with repeated language patterns. Neither experiment establishes performance on new writers.

```sh
"$py" -m cadbench.demo15
"$py" -m unittest tests.test_sections15 tests.test_model15 tests.test_gen15_review tests.test_bench15
```

## Private fitting with incomplete annotations

Keep original consented training cards, annotations, generated reviews, logs and weights under ignored local storage. Never add them to a public commit. The distributed checkpoint is reproducible from synthetic inputs alone.

Prepare a review JSON object keyed by each training submission's response digest. Each value has reviewed set to true and separate natural and reordered label objects. The example below illustrates one label object for the public demo. It omits the ambiguous source. Supply a label only where the description supports it.

```json
{"operations":["hole","rectangle"],"counts":[2,1],"sources":{"f3_y":null}}
```

Operations and counts align with headings before expansion. Null labels receive no direct loss. Source keys name target fields after expansion. Source values are one-based indices in mention order. For an unambiguous reference to the first bore use 1. Omit unspoken links, even if known from the drawing. The adapter verifies the original checksum, training split, consent, target fields and eligible source indices. A reviewer remains responsible for semantic accuracy.

```sh
umask 077
"$py" -m cadbench.human15 --cards runs/local/raw/*.jsonl --review runs/local/labels.json --output runs/local/fit
"$py" -m cadbench.bench15 --cards runs/local/raw/*.jsonl --weights runs/local/fit/private.pt --output runs/local/fit-check.json
```

These commands measure fit on the same examples. For generalization, reserve separate writers and designs, run the frozen reader on their evaluation cards, and report preview, pending, link and edit outcomes independently. The optional answer simulation consults the reference and must be reported separately. See the [protocol](BENCH15.md).
