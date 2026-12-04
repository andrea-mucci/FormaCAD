# Human language in FormaCAD Gen-9

There are two sources of supervision. Historical CAD documentation supplies operation labels for a question adviser and an encoder experiment. Private contributors can supply complete descriptions, annotated references and editable designs. No new volunteer submissions were available. The released cross-feature reader trained on synthetic descriptions.

## Historical training and evaluation

We added 37 passages from the pinned [CadQuery 2.1 sources](https://github.com/CadQuery/cadquery/tree/184a985066284c3895dc58499c0b6bcafaaaa15f), including tutorial prose about changing dimensions, to the [196 earlier passages](HUMAN7.md). The expanded training set has 150 CadQuery and 83 Open CASCADE excerpts. Each has one of nine operation labels. A passage can mention several operations, so the label represents the selected topic.

We added 26 evaluation passages from ten other [OCCT 7.5.0](https://github.com/Open-Cascade-SAS/OCCT/tree/628c0211d53c7fe1036a85e7a7b2b067c9c50f7a) headers. None shares a file or normalized wording with training. We excluded close copies before scoring. The extractor checks that each new evaluation passage has a Python SequenceMatcher ratio at most 0.65 against each training passage, using lowercased alphanumeric tokens. Related phrases, authors and operation families can overlap. The new excerpts cover six operation families. Some labels require the surrounding class for context. For example, preparing section wires can be part of lofting.

The dates, file notices and Git line attribution support historical human origin. Authorship was not independently attested. A line's last editor or a header's creator need not be the writer of a particular passage. Passage selection and labeling were AI-assisted. These labels do not establish how a person would describe a complete editable part.

### What changed in the question adviser?

Each adviser uses the same character network, seed, optimizer, inference threshold and evidence rule. A top choice counts even if the adviser withholds its suggested question. Correct and wrong hints count only questions the adviser would actually offer. The masked evaluation removes common operation names before classification. Augmented training adds a masked copy when removing names changes the text and leaves usable character features. This produces 367 training examples for the earlier corpus and 438 for the expanded corpus.

| Adviser | Top correct /98 | Correct hints | Wrong hints | Masked correct /98 | New OCCT top correct /26 |
|---|---:|---:|---:|---:|---:|
| Default Gen-5, 113 passages | 81 | 62 | 5 | 40 | 19 |
| Gen-7, 196 passages | 85 | 61 | 6 | 50 | 21 |
| Gen-7 data with masking | 78 | 56 | 8 | 48 | 19 |
| Expanded, 233 passages | 84 | 62 | 7 | 53 | 21 |
| Expanded with masking | 80 | 59 | 7 | 47 | 20 |

The 98 evaluations comprise 28 CadQuery, 21 FreeCAD and 49 OCCT passages, including the 26 new ones. On the new subset alone the expanded adviser offered 18 correct and one wrong hint, compared with 14 correct and two wrong for the default. Across all sources, the expanded adviser offered two extra wrong hints with no gain in correct hints. Masking during training also failed to improve overall accuracy. These small, single-seed results informed release selection. A fresh evaluation would be needed for an independent estimate.

Keep Gen-5 as the default. To try the expanded adviser, add `--intent-weights weights/human9.pt` to a Gen-9 proposal. It can suggest an operation-specific question after failure. It cannot approve a design or choose a placement. The separate encoder experiment in [Gen-9](GEN9.md) examines whether these historical labels transfer to the program reader.

### Provenance and reproduction

The [report](results/gen9/human.json) gives source line ranges, hashes, notices, class counts and individual decisions keyed by passage hash. The earlier [CadQuery and FreeCAD](results/gen5/human/source.json) and [OCCT](results/gen7/human/source.json) manifests cover the original rows. The extractor reads Git objects and pinned header bytes. It removes markup and folds whitespace without executing upstream source. No raw passage corpus is distributed here. Retain relevant notices with reconstructed copies. See [CadQuery's project and file-specific terms](HUMAN5.md) and the [OCCT license](results/gen7/human/LICENSE_LGPL_21.txt) and [exception](results/gen7/human/OCCT_LGPL_EXCEPTION.txt).

Use a full CadQuery checkout for Git attribution. By default the verifier fetches hash-checked FreeCAD and OCCT files. For offline use add `--freecad /path/to/FreeCAD-0.19 --occt /path/to/OCCT-7.5.0`. The OCCT tree must include both the [earlier](cadbench/human7_occt.json) and [new](cadbench/human9_occt.json) headers.

```sh
git clone --branch 2.1 --single-branch https://github.com/CadQuery/cadquery.git runs/cq-history
py=.venv/bin/python
"$py" -m cadbench.human9 runs/cq-history --verify
"$py" -m unittest tests.test_human9 tests.test_human8
```

Verification refits the three experimental variants, checks the optional weights within tolerance and compares all recorded results. For a separate run omit `--verify` and provide fresh paths for both `--weights` and `--output`.

## Collect descriptions from dimensioned drawings

For a controlled writing exercise, generate a private folder of standalone HTML cards. Replace these example anonymous codes with the assigned codes. Run once per collection so a writer stays in a single group.

```sh
.venv/bin/python -m cadbench.cards9 \
  --train A01 A02 --test B01 B02 --count 2 --seed 901 \
  --output runs/private9/cards
```

Each writer gets one to four cards. The seed changes dimensions while keeping each family and feature order in the same split. Writers in a group receive the same drawings so you can compare their descriptions. The tool rejects repeated writer codes and exact public multi-feature training or wording graphs. It compares the nominal and edited solids against reference geometry. The collector still needs to review the diagram, links and intended program.

Keep `manifest.json` local. It records the generated origin, writer assignments, graphs, tested edits and file hashes. Give each willing writer only their assigned HTML files. Each card shows a scaled top view, centre coordinates, sizes and equations for dimensions that must change together. It includes the assigned graph and split, with blank wording and unchecked consent. There is no example description. Writers can inspect the graph before confirming that their own words describe it. The form saves a local JSONL file and uploads nothing.

Check the returned writer, split, layout and graph against the manifest before intake. Keep the manifest with these records. The `diagram9-` layout prefix identifies elicited descriptions in the existing form format. Report them separately from spontaneous design requests. The diagrams, equations and feature order may influence phrasing. Generating cards creates no volunteer submissions. Training responses still need annotation. Evaluation responses stay unannotated. Never count generated targets as human designs.

## Private requests with cross-feature references

Assign anonymous writer codes, layout families and splits before showing model output. Keep writers, related layouts and ordered operation types separate across private training and evaluation. Public synthetic training may contain the same orders. Ask each writer to use their own words without AI assistance. Keep descriptions, derived weights and identifying information private under the contributor's terms.

1. Use the [offline contributor form](scripts/human7.html) to pair the original wording with the reviewed canonical graph and explicit permission for its assigned use. Check the intended dimensions, links and edits with the writer. Keep the original submission.
2. For training only, load the submission in the [offline annotation editor](scripts/annotate8.html). Mark the plate and each feature noun in design order. Mark each signed number and its applicable unit, including shared units. The number can occur in a later sentence after another feature.
3. Mark the relationship phrase beginning with the word that expresses the link. Include the explicit source. For example, if the last sentence says “Keep the window Y linked to feature 1”, mark **linked to feature 1** for the window's Y field. The field name supplies the owner label. The reviewed graph supplies the source and sign. Each field needs a distinct starting token. Confirm the labels and save the annotation.
4. Keep evaluation files unannotated. Unfamiliar or unrepresentable wording remains in evaluation. Record rejected training submissions and reasons separately. Avoid rewriting difficult examples to fit the reader.

The importer reuses the [Gen-8 formats](HUMAN8.md). Gen-9 allows fields from different owners to interleave. It checks units, graph reconstruction, explicit owner and reference cues, nominal solids, declared consent and splits. It rejects repeated normalized wording and exact public graphs from the Gen-7 through Gen-9 multi-feature training and wording suites. It also checks evaluation input collisions under the public and privately fitted token vocabularies. These checks cannot verify identities, rights, intent, related layouts assigned different codes or every near paraphrase.

```sh
py=.venv/bin/python
"$py" -m cadbench.human9_intake \
  --train runs/private9/annotated/*.jsonl --test runs/private9/test/*.jsonl
"$py" -m cadbench.human9_intake \
  --train runs/private9/annotated/*.jsonl --test runs/private9/test/*.jsonl \
  --reviewed --output runs/private9/fit
"$py" -m cadbench.cad_request propose "$prompt" --mode gen9-whole \
  --reference-weights runs/private9/fit/model9.pt --output runs/private9/proposal
```

Set `$prompt` to a new description. The first command validates the files. The second refits from scratch on the synthetic corpus plus the approved private training rows. Writer and layout codes and evaluation submissions stay out of the optimizer. Use a fresh private folder. The checkpoint vocabulary can contain private words.

### How the private comparison is scored

The importer chooses an edit from the reviewed target before either reader sees the evaluation request. It perturbs every independent driver by a distinct amount, trying the opposite direction or smaller steps if necessary. A reference that cannot support any trial stops evaluation for review. A linked dimension should follow its source after the edit.

The private `aggregate.json` compares the released and refitted standalone readers on the same evaluation requests. Verification requires exact graph agreement and matching original and edited solids against the independent geometry construction path. The report separates refusals, invalid solids, wrong graphs and geometry failures. It counts gains and losses per request and averages verified fractions equally across writers. The link count measures recovered expected field relationships among nominally valid proposals, with all expected links in the denominator. An extra or incorrect link can still fail the full graph comparison. Keep small-group results private if they could identify contributors.

The automated training test uses synthetic fixtures and one optimizer step. It checks data isolation and functionality. No private accuracy estimate is available.
