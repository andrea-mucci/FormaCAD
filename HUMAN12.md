# Gen-12 historical CAD language and independent requests

Two different datasets serve different tasks. The published field ranker learned from 2,769 historical descriptions. A separate offline workflow can train the long design transformer on consented descriptions of complete parts. **No participant responses were available.** The blank forms request permission and the automated tests use artificial responses. The released design reader still trains on synthetic requests.

## Suggest a parameter

In a Gen-12 conversation, try `/rank hole diameter`. The rankings show candidate independent fields. Check the feature and any dependent dimensions before editing. The command cannot change the part. A ranking can be returned even for unrelated wording. Scores are uncalibrated.

From the [local environment](README.md#run-locally), try the standalone command on a reviewed request or a supported CadQuery script. The script importer uses static parsing.

```sh
py=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m cadbench.human12 rank results/gen11/demo/native/request.json "hole diameter"
```

## Historical data and attribution

The [extractor](cadbench/human12_data.py) uses the [Gen-11 file hashes](cadbench/human11_sources.json) and [additional pinned files](cadbench/human12_sources.json). The repositories and historic revisions support attribution to their contributors. We have no independent confirmation of who wrote each line. This material consists of parameter explanations, including general geometry library arguments. It cannot establish performance on unsolicited human design requests.

| Project and pinned revision | Role | Rows | Evidence |
|---|---|---:|---|
| [BelfrySCAD and BOSL2 contributors](https://github.com/BelfrySCAD/BOSL2/tree/f174071dc2e2529591ab87417e87d8daead0b1bb) | Train | 1,752 | Documented arguments matched to module or function declarations |
| [Gumyr and build123d contributors](https://github.com/gumyr/build123d/tree/c57a4a66ba59224a18af10d3af0eb71c3cb96851) | Train | 369 | Python argument documentation |
| [Michael Dawson-Haggerty and trimesh contributors](https://github.com/mikedh/trimesh/tree/c6e6200fcddb4f8f00b60b1167a31499c5ee5b18) | Train | 648 | First description lines under Parameters matched to Python signatures |
| [FreeCAD contributors](https://github.com/FreeCAD/FreeCAD/tree/d29fd7d9cb9fb280a1eb47f55e3c73c46d637ba2) | Evaluate | 129 | C++ property labels |
| [CadQuery contributors](https://github.com/CadQuery/cadquery/tree/184a985066284c3895dc58499c0b6bcafaaaa15f) | Evaluate | 34 | Inline descriptions of numeric assignments |
| [JSCAD contributors](https://github.com/jscad/OpenJSCAD.org/tree/b4d808a34fccd3fc72a327921dfd9fa997de9d99) | Evaluate | 88 | JSDoc option descriptions matched to adjacent defaults |

The [report](results/gen12/human.json) records locations, field names, hashes and outcomes. It omits upstream passages and scripts. Consult the original notices before reuse. The two additional projects publish MIT notices for [trimesh](https://github.com/mikedh/trimesh/blob/c6e6200fcddb4f8f00b60b1167a31499c5ee5b18/LICENSE.md) and [JSCAD](https://github.com/jscad/OpenJSCAD.org/blob/b4d808a34fccd3fc72a327921dfd9fa997de9d99/LICENSE). See [earlier attribution](HUMAN11.md#paired-historical-data) for the other projects.

Every example has at least two choices from the same declaration or example. The extractor excludes one JSCAD description already present in Gen-11 training, then removes duplicate and evaluation wording from training after case and punctuation normalization. It preserves repeated evaluation labels with distinct contexts. The original 1,098 training examples remain and 1,671 are new. Related wording and authors may overlap. Project separation applies to this ranking study. FreeCAD and CadQuery are established development sets. JSCAD is new to this comparison.

## What improved

Each score counts the intended field ranked first. The third column shows the revised model trained on only the original 1,098 examples.

| Evaluation | Gen-11 | Gen-12 with original data | Gen-12 with expanded data | Character trigrams |
|---|---:|---:|---:|---:|
| FreeCAD | 96/129 | 96/129 | 101/129 | 102/129 |
| CadQuery | 30/34 | 28/34 | 27/34 | 31/34 |
| JSCAD | 77/88 | 79/88 | 78/88 | 76/88 |
| Combined | 203/251 | 203/251 | 206/251 | 209/251 |
| Combined after masking field words | 56/251 | 55/251 | 57/251 | 60/251 |
| Correct reproduced CadQuery edits | 29/33 | 27/33 | 26/33 | 30/33 |

Additional data helped FreeCAD and slightly reduced both other scores. Alphabetical order breaks ties. Requiring an unambiguous first choice lowers the trigram result to 196/251 and leaves Gen-12 at 206/251. Masking removes words from all candidate names and their common expansions from the query. Performance falls sharply, so the interface continues to show text baselines alongside the model. [Geometry checks](HUMAN11.md#does-the-intended-edit-survive) repeat the earlier 2% perturbation experiment. One CadQuery parameter remains unavailable. These are generated edits with known targets.

The 99,361-parameter neural ranker combines hashed word and character features with lexical agreement, approximate spelling similarity, word positions and coverage across parts of a field name. Separate 24-dimensional projections interact by elementwise multiplication. A small scoring network learns with cross-entropy over the candidate fields. Both Gen-12 fits use seed 121, batches of 32 grouped by candidate count, AdamW at 0.006 and ten epochs. This is one seed. The changed architecture, schedule and number of training updates prevent attributing all changes to dataset size.

```sh
"$py" -m cadbench.human12 verify
"$py" -m cadbench.human12 fit --weights runs/new-fields.pt --report runs/new-fields.json
"$py" -m unittest tests.test_human12
```

Verification downloads hash-checked files, refits both Gen-12 variants, compares the released tensors, reruns the Gen-11 comparison and rebuilds edits. Verification reports whether the whole record matches exactly. An identical BREP stream and a passing geometric comparison both establish agreement in this benchmark. If the proof method alone changes, verification lists those row indices. All scores, labels, edited outcomes, hashes and other fields must still match. For either command, pass `--sources /path/to/cache` for offline use with paths matching the manifests. Use fresh destinations for fitting.

## Collect complete design requests privately

Generate the ten consent forms locally. The [card audit](results/gen12/human_cards.json) checks original and edited geometry and excludes exact matches to the Gen-12 synthetic training graphs, scaling holdout and wording suite. Three of ten operation orders also occur in synthetic training. The private training and evaluation groups have distinct layouts and feature orders. The drawings are synthetic. Writers supply original prose.

```sh
umask 077
mkdir -p runs/private/{raw,annotated,test}
"$py" -m cadbench.human12_intake cards runs/private/cards
"$py" -m cadbench.human12_intake audit > runs/private/cards.json
cmp runs/private/cards.json results/gen12/human_cards.json
```

1. Assign each willing writer a distinct anonymous code and **one group only** before collection. Give them only their assigned HTML files. Each group includes one plate at each length from four through eight features. Avoid examples of preferred wording.
2. Writers open the files offline, describe the part, review the use terms and optionally download and return their JSONL responses privately. Evaluation responses grant no training permission. Preserve original files, check permission and authorship, remove identifying material with the writer's involvement and exclude unapproved submissions. The software cannot authenticate a writer.
3. Store approved training responses in `runs/private/raw` and evaluation responses in `runs/private/test`. Keep evaluation wording intact, including difficult or unrepresentable requests. Record omissions and ambiguity separately. Exact scoring assumes the assigned graph was intended. A vague or incomplete request can make a refusal reasonable even though it receives no exact credit.
4. For each training response create an annotation sheet. The command prints the target graph. Keep each sheet on one JSON line.

```sh
"$py" -m cadbench.human12_intake sheet \
  runs/private/raw/formacad-train-4-A01.jsonl runs/private/annotated/A01-4.jsonl
```

In the sheet, leave `submission` unchanged. In `marked`, surround each anchor with double brackets. For example, `[[plate:plate]]` marks the plate word and `[[f1:hole]]` marks the first feature. Use `[[width:184]]` for a literal, leaving its unit outside the brackets. Mark a signed coordinate in full, as in `[[f1_x:-63]]`. For a linked field include the relationship and its source, as in `[[f3_y:same as feature 2]]`. Use the exact parameter names from the printed graph. Mark each feature, plate dimension and feature dimension once. Removing the markers must recover the original text exactly. Set `reviewed` to true only after checking the interpretation, consent and annotations.

The importer derives unit positions and replays the labels against the assigned graph. The reader needs feature anchors in design order and explicit evidence it can represent. Keep unsupported training wording for permitted error analysis only. Never rewrite it as purported participant language. The checker rejects duplicate wording, cross-group writer codes, layouts and operation orders. It screens the public training, wording and scaling sets and compares evaluation inputs under both training vocabularies. Review near-duplicates and related writers manually.

```sh
"$py" -m cadbench.human12_intake compare \
  --train runs/private/annotated/*.jsonl --test runs/private/test/*.jsonl
"$py" -m cadbench.human12_intake compare \
  --train runs/private/annotated/*.jsonl --test runs/private/test/*.jsonl \
  --reviewed --size small --output runs/private/fit
"$py" -m cadbench.cad_request propose "$prompt" --mode gen12-whole \
  --long-weights runs/private/fit/model12_small.pt --output runs/private/review
```

Set `prompt` to a new description. The fit initializes a new reader on the public synthetic corpus plus approved annotated requests. Use `--size large` for the larger reader, which writes `model12.pt`. Choose the comparison before examining the evaluation set. The same held-out submissions score the matching public and private readers. [Scoring](HUMAN9.md#how-the-private-comparison-is-scored) checks exact editable graphs, original and edited solids, linked fields and mean per-writer accuracy. The report omits writer codes and text. Keep responses, annotations, derived vocabularies, checkpoints and identifying small-group results private. The included synthetic smoke test confirms the fitting path only.
