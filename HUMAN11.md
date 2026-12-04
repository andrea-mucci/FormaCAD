# Gen-11 historical CAD training and private dialogue evaluation

A useful first question before editing a part is which parameter a description refers to. This experiment learns that mapping from documentation paired with declared fields. It tests retrieval separately from understanding an entire change request. No new participant submissions were available.

## Find a field

From the [local environment](README.md#run-locally), run

```sh
py=.venv/bin/python
"$py" -m cadbench.human11 rank results/gen10/conversation/initial.json "diameter of the hole"
```

The neural ranking puts `f1_diameter` first. You can supply your own reviewed JSON or a supported CadQuery Python file. The importer parses a restricted grammar without running the script. The command lists independent parameters only. On reviewed plate requests it adds feature names, indices and roles to help distinguish fields like `f1_y` and `f2_y`. A dependent field may need to be traced back to its driver manually.

Scores indicate order within each method. They are uncalibrated, and even unrelated descriptions get a ranking. Always review the target. This optional tool cannot change a part or silently override a conversation. The public generation and edit transformers have their own training procedures.

## Paired historical data

The [extractor](cadbench/human11_data.py) checks the [file hashes](cadbench/human11_sources.json) and identifies documented fields within each declaration. At least two distinct candidate names are required. Candidate lists include the other documented fields in that local group. The model receives a description and those names. It never receives the correct choice as an input label or a source filename.

| Project and source | Role | Examples | Pairing |
|---|---|---:|---|
| [BOSL2 contributors](https://github.com/BelfrySCAD/BOSL2/tree/f174071dc2e2529591ab87417e87d8daead0b1bb) | Train | 729 | Argument descriptions matched to the immediately following OpenSCAD module or function signature |
| [Gumyr and build123d contributors](https://github.com/gumyr/build123d/tree/c57a4a66ba59224a18af10d3af0eb71c3cb96851) | Train | 369 | Python documentation matched to function or constructor arguments |
| [FreeCAD contributors](https://github.com/FreeCAD/FreeCAD/tree/d29fd7d9cb9fb280a1eb47f55e3c73c46d637ba2) | Evaluate | 129 | Property labels from C++ declarations grouped by constructor |
| [CadQuery contributors](https://github.com/CadQuery/cadquery/tree/184a985066284c3895dc58499c0b6bcafaaaa15f) | Evaluate | 34 | Inline descriptions of numeric assignments in nine examples |

There are 1,098 distinct normalized training descriptions. The extractor takes the first description line, trims selected default-value suffixes and drops training repeats, including any normalized wording present in evaluation. It preserves repeated held-out labels because each occurrence points to a specific declaration. Some descriptions are terse, incomplete or ambiguous. Near paraphrases, authors and terminology can overlap. Project separation applies to this ranker only. Some evaluation examples appeared in earlier FormaCAD work.

These historical revisions date from 2021–2023. Their provenance supports human origin, but individual authorship has no independent attestation. The [released record](results/gen11/human.json) stores source locations, field names, hashes and decisions. It omits the upstream passages and CAD scripts. For reuse consult each pinned revision and file notices, including [BOSL2's BSD license](https://github.com/BelfrySCAD/BOSL2/blob/f174071dc2e2529591ab87417e87d8daead0b1bb/LICENSE), build123d's Apache 2.0 headers, FreeCAD's LGPL notices and [CadQuery's Apache 2.0 license](https://github.com/CadQuery/cadquery/blob/184a985066284c3895dc58499c0b6bcafaaaa15f/LICENSE).

## Results

| Method | FreeCAD | CadQuery | FreeCAD with field words removed | CadQuery with field words removed |
|---|---:|---:|---:|---:|
| Fraction of name tokens mentioned, including aliases | 98/129 | 30/34 | 20/129 | 9/34 |
| Character trigram overlap | 102/129 | 31/34 | 22/129 | 14/34 |
| Neural ranker trained on split field names | 94/129 | 31/34 | 14/129 | 7/34 |
| Neural ranker trained on historical descriptions | 96/129 | 30/34 | 21/129 | 10/34 |

Ties use alphabetical field order. The trigram method tied for first on 27 FreeCAD and three CadQuery cases. Counting only unique correct first choices gives it 92 and 30. The historical model had no first-place ties on the original descriptions. Removing words and common expansions from **all** candidate names tests reliance on explicit naming. In that condition every token-overlap score ties. Even the best masked results are weak. The historical model has insufficient evidence to automate field selection.

### Does the intended edit survive?

The importer exposed 33 of the 34 documented CadQuery assignments as editable parameters. The polygon side count stayed fixed. All 33 intended edits changed the solid and matched the corresponding source change. Thirty-one pairs had identical BREP streams. Two additional pairs passed geometric comparison. The historical model selected and reproduced 29/33 edits, as did token overlap. The trigram and names-only neural methods each reproduced 30/33. These probes reuse the same nine designs and descriptions as the CadQuery ranking evaluation.

For each supported assignment we increase its value by 2% in the original source, statically reimport the modified example and rebuild the solid. We also change the named parameter in the original imported graph and check that both paths agree. For each ranking method the trial gives its selected parameter that same new value. A success requires the intended name, a detectable change from the original solid and agreement with the modified-source geometry. If the chosen name is correct, the already checked named edit supplies the geometry. Both paths share the importer and OCCT. Comparisons validate single solids, reject different volumes or bounds beyond tolerance, accept matching BREP streams and otherwise check symmetric difference. Inconclusive comparisons receive no credit. The 2% change is a generated probe. The upstream authors supplied parameter descriptions and original values. This test does not measure interpretation of a human conversation.

### Training

The 99,097-parameter [ranker](cadbench/human11.py) splits identifiers and hashes words and character trigrams into 2,048 bins. Separate 24-dimensional projections represent the description and each candidate. Their elementwise product and seven lexical features enter a small neural scoring head. A softmax loss compares all documented candidates from the same group. Training uses one seed, 20 epochs, batches of 24 and AdamW with learning rate 0.007. The names-only comparison has identical groups, labels and schedule. It replaces descriptions with the target identifier split into words. Only the historical checkpoint ships. The study has no estimate of variability across seeds or independent writers.

## Reproduce

```sh
"$py" -m cadbench.human11 verify
"$py" -m cadbench.human11 fit --weights runs/fields.pt --report runs/fields.json
"$py" -m unittest tests.test_human11
```

Both data commands download the pinned source files by default. To run offline, add `--sources /path/to/cache` with files arranged under the project paths in the hash manifest. Use new output paths for fitting. Verification refits both models, compares the released tensors, rebuilds the edited solids and checks the full recorded report.

## Evaluate private follow-up messages

The [existing offline form](scripts/followup10.html) grants evaluation permission only. Follow the [collection procedure](HUMAN10.md#collect-independent-follow-up-wording) with independent writers and a separate writer code for each participant. Keep the downloaded responses private. After checking permission, authorship and completeness, run

```sh
"$py" -m cadbench.human11_followup --reviewed runs/private/followups/*-followup10.json
```

The [comparison](cadbench/human11_followup.py) resets both editors to the same previous turn before each instruction. It checks the exact named graph for three intended changes and counts transitions between exact edits, wrong edits, questions and refusals. Equivalent formulas in a different term order may fail strict matching. The aggregate omits text and writer codes. Keep small groups private if aggregate counts could identify participants. These responses must stay out of training. The separate [private training workflow](HUMAN10.md#train-the-larger-transformer-on-private-requests) covers consented short design descriptions and refits the Gen-10 reader only.
