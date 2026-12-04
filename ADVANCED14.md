# Neural operation and placement prediction

The Gen-14 plate reader can infer a feature type, which measurement belongs to each field, which edge locates a feature, and which measurements describe a rectangular pattern. It works with short, comma-separated phrases. The [reader](cadbench/advanced14.py) emits an editable graph and checks it against a second construction before offering it for review.

## Try an edge-driven pattern

After [local setup](README.md#run-locally), choose a fresh output directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
prompt='Plate 150 x 100 x 10 mm. Use a counterbore, 25 mm from left, 20 mm from bottom, 5 mm pilot, 10 mm mouth, 3 mm deep, 3 columns, x spacing 50, 2 rows, y spacing 60. Add a horizontal slot, x 0, y 0, length 30, width 7.'
"$py" -m cadbench.chat14 --prompt "$prompt" --output runs/advanced14-demo
```

Inspect the operation and measurement assignments in the initial review. The first counterbore starts at X −50, Y −30 mm relative to the centre. The last one is at X 50, Y 30 mm. The slot stays at the centre. After accepting the unchanged proposal, try the following edits.

```text
set plate width to 160 mm
set parameter f1_pitch_x to 48 mm
/fields
/save
/quit
```

The first X coordinate becomes −55 mm because its 25 mm left inset stays fixed. The third column moves to X 41 mm. Edit the independent inset with `set parameter f1_left to 30 mm`. Keep a separate record of the approved design if you change it in the browser.

## Input and output limits

* Start with `Plate W x D x T mm.` Use one sentence per feature. Separate the operation name and each measurement with commas. The noun phrase and measurements can appear in any order within a sentence.
* Supported kinds are through holes, pockets, solid bosses, rectangular windows, horizontal and vertical slots, counterbores, 90° countersinks, bored bosses and recessed bosses. The [vocabulary](cadbench/advanced14_words.py) lists the accepted cues. Slot length includes both rounded ends. For a counterbore or countersink, supply pilot and mouth diameters. The counterbore also needs a recess depth. Boss bores are through holes unless a recessed boss is specified.
* Supply either a signed centre X or a positive distance from the left or right edge. Supply either a signed centre Y or a positive distance from the top or bottom edge. Distances locate feature centres. Named dimensions default to millimetres. Explicit cm and inch lengths are converted before CAD compilation.
* Give a count and centre spacing for each repeated axis. The first instance counts. Columns advance along positive X and rows along positive Y, even when measured from the right or top. Counts are discrete. Changing the count requires a new proposal. The expanded graph allows up to 16 features and 64 independent or derived fields.
* The network needs complete dimensions. In Gen-14 chat, write `? columns` or `x spacing ?` to answer questions before prediction. For entirely omitted fields use the [explicit conversation syntax](GEN13.md#supported-descriptions). The neural operation reader has no cross-sentence attention. Use the editor to link dimensions between independent groups. Arbitrary attachment planes, rotation, polar arrays and free placement instructions remain outside this reader.

## Training and inference

The [training script](cadbench/advanced14_train.py) generated 4,800 single-operation annotation examples with seed 1403. They teach label assignment. Their random quantities need not form valid solids. The network never sees a numeric magnitude. The scanner replaces each length or count with a marker and retains the exact value for later binding.

The 42,699-parameter model trains from scratch on CPU for six epochs with AdamW, batch size 64 and learning rate 0.002. It sums 48-dimensional word embeddings within each phrase and uses two four-head self-attention layers across the phrase set. Neither stage encodes position. Reordering the fields permutes the output assignments. This also means the reader cannot learn distinctions that depend on word order within a phrase.

A second training run reproduced the vocabulary and all learned tensors exactly.

A ten-way head predicts the operation on the nonnumeric phrase. A 17-way head predicts each numeric role, including four edge choices and separate X and Y repeat counts and pitches. Both heads use cross-entropy. The decoder requires a top softmax score of at least 0.80 for each prediction. These scores are uncalibrated. A shared inventory of unlabelled cue combinations rejects unsupported and conflicting phrases before inference. The compiler checks the predicted field set, converts edge offsets to live stock-dependent coordinates, and expands predicted repeats into affine links. Counts, signs and lengths come from the source numbers. A trace stores the per-phrase labels and scores. Replay recompiles those assignments from the original text.

## Evaluation

The [operation benchmark](results/gen14/advanced.json) was constructed after freezing the checkpoint. It compares the Gen-13 combined parser with the isolated Gen-14 operation reader. Twenty synthetic layouts cover all ten operation types, each with a separate centre hole and either a row or a grid. The reordered descriptions also change units and phrasing. Ten grid descriptions are restated in prose outside the supported format. Twenty invalid controls test collisions, counts with units, duplicate or incomplete repeat specifications and unsupported operations.

| Cases | Gen-13 combined | Gen-14 operation reader |
|---|---:|---:|
| Ordered descriptions verified | 0/20 | 20/20 |
| Reordered descriptions verified | 0/20 | 20/20 |
| Freer descriptions verified | 0/10 | 0/10 |
| Invalid controls refused | 20/20 | 20/20 |

On freer descriptions the Gen-13 baseline returned four incorrect proposals, asked four questions and refused two. The isolated advanced reader refused all ten. The combined Gen-14 route can invoke other readers outside this syntax.

For a valid design, the graph must match an independently positioned flat reference both initially and after a simultaneous stock, size and pitch edit. The edit uses named drivers, so an equivalent graph with different parameter names may fail. The neural reader must also recover every intended phrase label and replay its trace. Controls pass on refusal or a blocking question. The same layouts recur, and all phrasing is synthetic. No first operation sentence matches training exactly, but the lexical cues are familiar.

A [dictionary check](results/gen14/advanced_lookup.json) learned 77 distinct cue signatures from the same training annotations with no conflicting labels. It recovered **40/40** complete assignments in the two supported suites. This comparison evaluates labels only. The limited vocabulary makes the task simple enough for a lookup table. To establish a practical benefit from attention, the next experiment should include genuinely ambiguous phrases whose meanings depend on neighboring fields and independent human wording.

## Combined parser and follow-up changes

The [initial combined parser](results/gen14/advanced_before.json) inherited four incorrect proposals on the prose cases. In each case the proposed solid disagreed with the nominal reference. The [pattern reader](cadbench/pattern14.py) now recognizes a separate sentence specifying rows or columns. For supported phrasing it attaches the counts and pitches to the preceding operation before neural assignment. Unsupported clauses within that branch stop the proposal.

For example, try `Plate 110 x 90 x 9 mm. Place a through hole 20 mm from the left and 20 mm from the bottom, with diameter 5 mm. Use two rows separated by 4 cm and three columns spaced 30 mm apart.` The review includes the normalized wording.

The [combined rerun](results/gen14/advanced_combined.json) verified all ten prose cases with the expected assignments and edited geometry. Both combined versions also verified all 40 delimited descriptions and refused all 20 invalid controls. The improvement on prose comes from the added normalization rules. The neural weights stayed fixed.

The reports use the same pair and suite identifiers as [the isolated benchmark](results/gen14/advanced.json). The original router and weight digests are recorded with each comparison. The later comparison reuses the prompts that motivated the change, so treat it as a development result.

## Reproduce

```sh
mkdir -p runs
"$py" -m cadbench.advanced14_eval --jobs 2 > runs/advanced14.json
"$py" -m cadbench.advanced14_combined --jobs 2 > runs/advanced14-combined.json
"$py" -m cadbench.advanced14_lookup > runs/advanced14-lookup.json
"$py" -m unittest tests.test_advanced14
"$py" -m cadbench.advanced14_train --output runs/advanced14.pt
```

Pass a local checkpoint as the second argument of `advanced14.predict` for a separate prediction. The published benchmark uses the shipped checkpoint.

To replay the original router without changing your checkout, use a fresh archive and replace the router only in that copy.

```sh
python_bin="$PWD/.venv/bin/python"
scratch=$(mktemp -d)
git archive HEAD | tar -x -C "$scratch"
(
  cd "$scratch"
  cp results/gen14/router_before.txt cadbench/gen14.py
  "$python_bin" -m cadbench.advanced14_combined --jobs 2 > before.json
  cmp before.json results/gen14/advanced_before.json
)
```
