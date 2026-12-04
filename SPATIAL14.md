# Unordered loft and sweep dimensions

The spatial reader accepts a short, comma-separated list in any order. Give one positive length and an explicit unit in each clause. The reader returns the operation, each field assignment, converted millimetres and the command that the bounded Gen-13 compiler will use. Check these before exporting.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
loft='Upper rise 9 mm, 18 mm cap diameter, base diameter 42 mm, first rise 1.4 cm, waist diameter 32 mm'
sweep='Horizontal offset 5 mm, 0.4 cm rod diameter, vertical travel 30 mm'
"$py" -m cadbench.spatial14 "$loft"
"$py" -m cadbench.spatial14 "$sweep"
"$py" -m cadbench.spatial14 "$loft" --approve-export runs/my-loft14
"$py" -m cadbench.spatial14 "$sweep" --approve-export runs/my-sweep14
```

Use fresh output folders. Open `converted/00000/native/part.FCStd` or `converted/00000/part.py`. The [loft](results/gen14/loft/verification.json) has three coaxial circular sections with two independent rises. The [sweep](results/gen14/sweep/verification.json) follows a fixed family of interpolated XZ splines, starting at the origin and bending toward positive X. See [the construction and reference definitions](GEN13.md#standalone-spatial-parts). The nominal states and a 5% change to each input passed 20 FreeCAD and CadQuery reimport comparisons across the two examples. The sweep reference shares OCCT's pipe implementation.

## What the network learns

The [reader](cadbench/spatial14.py) has 9,898 parameters. Each clause becomes a mean of word embeddings. A four-head attention layer sees the set without slot positions. A pooled head predicts the operation and a shared head predicts each measurement's role. Reordering clauses therefore permutes their outputs without changing the pooled prediction, apart from floating-point effects. Numeric values and units bypass the network. The compiler copies them from the input. The three versus five required dimensions make the operation itself easy to distinguish.

The vocabulary, shape families and number of fields are deliberately limited. Within-clause word order is lost, so inspect even high-scoring assignments. Scores are uncalibrated. The reader rejects unknown terms, inconsistent cues, duplicate or missing fields, low scores and out-of-range geometry. It does not predict arbitrary rails, section shapes or multiple connected operations. Use the plate conversation for plate features.

The [training script](cadbench/spatial14_train.py) fits from scratch on 2,048 synthetic label assignments. Training values are incidental to the labels and hidden from attention. They are not a corpus of validated solids. The fit uses seed 1414, AdamW, learning rate 0.004, batches of 64 and 12 epochs. Half the permutations of each field set are reserved before generating examples.

The [evaluation](results/gen14/spatial.json) checks the other 60 loft and three sweep orders with familiar labels. All 63 matched the intended parameters and passed original and edited solid checks. Two of four assistant-written descriptions worked. Ten invalid controls were refused. The exact phrase lookup uses the same filler and operation-word removal, then compares parameter bindings without rebuilding geometry. An initial lookup score of 62/63 stripped the operation word only on the dictionary side. Applying the same normalization to the request gave 63/63. Lookup also matched the free-description and refusal counts. There is no measured neural advantage on this vocabulary.

```sh
mkdir -p runs
"$py" -m cadbench.spatial14_train runs/spatial14.pt
"$py" -m cadbench.spatial14_eval > runs/spatial14.json
cmp runs/spatial14.json results/gen14/spatial.json
```
