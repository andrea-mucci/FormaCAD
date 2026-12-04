# Historical CAD language in Gen-5

Gen-5 trains the **fallback question adviser** on 113 attributed CadQuery excerpts, up from 36. It predicts one of nine operation families when generation fails. A high enough score plus matching character sequences permits a predefined question. This component cannot select a solid, resolve competing placements or approve an export. The advanced operation generator and clarification policy have separate evaluations.

There were no new volunteer submissions in this release. Historical prose gives us terminology and examples of how contributors describe operations. It provides little evidence about what a customer means in a complete design request.

## Data and attribution

The [manifest](results/gen5/human/source.json) records revisions, paths, line spans, file and text hashes, training attribution, labels and evaluation decisions. The reconstruction script reads pinned source bytes without running upstream code.

* **Training** retains the 36 [Gen-4](HUMAN4.md) test comments and docstring excerpts. It adds 77 passages from two CadQuery 2.1 API files. Each new passage comes from a method docstring. The extractor checks its enclosing Python definition against the assigned operation, removes field labels and formatting, joins lines and preserves the original wording. Some passages describe one argument or a limitation. Labels are AI-assisted annotations and can depend on context omitted from a passage.
* **Human origin** is inferred from the historical 2021 release and Git line attribution. The recorded contributors last edited the relevant lines. No individual authorship attestations were collected. No generated paraphrases, private descriptions or prior evaluation-only submissions entered this fit.
* **CadQuery test** retains the same 28 excerpts from separate files as Gen-4. This is a known comparison set. File hashes and normalized wording are disjoint across splits. Authors, concepts, layouts and similar sentences can overlap. None of the seven transfer source names or hashes is admitted. Training uses no example scripts or tutorial files.
* **FreeCAD transfer** uses 21 distinct English command tooltips from [Part](https://github.com/FreeCAD/FreeCAD/blob/d29fd7d9cb9fb280a1eb47f55e3c73c46d637ba2/src/Mod/Part/Gui/Command.cpp) and [PartDesign](https://github.com/FreeCAD/FreeCAD/blob/d29fd7d9cb9fb280a1eb47f55e3c73c46d637ba2/src/Mod/PartDesign/Gui/Command.cpp) in FreeCAD 0.19. These short instructions are evaluation only. Related commands can have almost identical wording. Labels collapse additive and subtractive variants into broad families, including groove under revolution and thickness under shell. This is cross-project terminology recognition.

The published materials include the fitted checkpoint and metadata. Reconstruct the excerpts locally. Keep source notices with derived copies. CadQuery carries an [Apache 2.0 notice](results/gen4/human/CadQuery-LICENSE.txt). Its [cq.py](https://github.com/CadQuery/cadquery/blob/184a985066284c3895dc58499c0b6bcafaaaa15f/cadquery/cq.py) also has a file-specific copyright notice for Parametric Products Intellectual Holdings, LLC, 2011–2015, and an [LGPL 2.1 or later notice](results/gen5/human/LGPL-2.1.txt). See also the original [shape methods](https://github.com/CadQuery/cadquery/blob/184a985066284c3895dc58499c0b6bcafaaaa15f/cadquery/occ_impl/shapes.py). The FreeCAD source files carry their own notices. The optional normalized export is for local experiments and omits upstream headers.

## Results

Both advisers use the same hashed character features, 32 hidden units, seed, 80 optimization steps and suggestion thresholds described in [HUMAN4.md](HUMAN4.md). Only the training rows changed. The keyword comparison takes the first recognizable operation stem and abstains if none appears. The masking diagnostic removes those same words at inference and still takes the network's highest class. This can leave little meaningful text.

| Measure | CadQuery, 28 excerpts | FreeCAD, 21 tooltips |
|---|---:|---:|
| First keyword correct, abstentions count as misses | 26 | 17 |
| Gen-4 highest class correct | 22 | 15 |
| Gen-5 highest class correct | 23 | 18 |
| Gen-4 correct among offered hints | 19/21 | 13/14 |
| Gen-5 correct among offered hints | 18/21 | 15/15 |
| Gen-4 correct with names removed | 11 | 6 |
| Gen-5 correct with names removed | 13 | 6 |

Gen-5 improved the highest class on both sets. It also offered one more wrong hint on CadQuery. The keyword baseline won on CadQuery, and both networks rely heavily on operation names. These small tests do not establish improved conversational understanding or fewer unnecessary questions. Collect independently worded, dimensioned requests and actual clarification outcomes before using the adviser to make design decisions.

## Reproduce the public fit

From the project root, use a complete CadQuery checkout for Git attribution. By default the verifier fetches just two FreeCAD source files and checks their SHA-256 digests. For offline verification, add `--freecad path/to/FreeCAD-0.19` with the original line endings intact.

```sh
git clone --branch 2.1 --single-branch https://github.com/CadQuery/cadquery.git runs/cq-history
py=.venv/bin/python
"$py" -m cadbench.human5 runs/cq-history --verify
"$py" -m unittest tests.test_human5
```

Verification reconstructs all 162 records, refits the network, checks weights within numerical tolerance and compares provenance and every saved decision. Add `--local-train runs/attributed.jsonl` to export the 113 normalized training records into a new local file. To train a separate public-data experiment, omit `--verify` and set both `--weights runs/adviser.pt` and `--output runs/adviser.json`. Otherwise training replaces the repository checkpoint and report.

## Add consented descriptions privately

Use the [offline contribution form](scripts/human4.html) and [review procedure](HUMAN4.md#collect-original-descriptions-privately). Collect single-operation intent descriptions from separate writers and layout families for training and evaluation. Keep private material outside public archives. Never repurpose evaluation-only submissions. The importer checks permission fields, disjoint aliases and layout codes, and normalized duplication against all historical splits. Reviewers must still check rights, authorship, labels, paraphrases and benchmark overlap.

```sh
py=.venv/bin/python
"$py" -m cadbench.human5_intake --repo runs/cq-history \
  --train runs/private/train/*.jsonl --test runs/private/test/*.jsonl
```

The command validates only. After review, append `--reviewed --output runs/private/new-fit` to mix private training rows with the 113 public training rows and compare against the released adviser on private test writers. The new directory contains local weights and aggregate counts. Keep both private, especially for small groups. Use `--mode gen5 --intent-weights runs/private/new-fit/intent.pt` when proposing a design. For operation boundaries, continue using the separate Gen-4 segmentation intake and `--segment-weights`.
