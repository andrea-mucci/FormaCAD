# Gen-11 longer design reader

The [reader](cadbench/model11.py) accepts four to six named features on a centered rectangular plate. Supported features are through holes, rectangular through windows, circular pockets and cylindrical bosses. Supply the operations in design order. A later instruction may assign an earlier field. Name linked sources by their global feature number, counting from one after the plate. A link copies the corresponding field or reverses the sign of a coordinate. The [example](cadbench/model11_data.py) includes a chain of three dependent Y coordinates.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.model11_data import PART; print(PART)')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen11 --output runs/four-features
```

Use a fresh output directory and review the resulting graph. For example, changing the hole Y to −9 mm should move the window to −9 mm, the pocket to +9 mm and the boss to +9 mm. Geometry checks alone cannot detect a valid feature linked to the wrong source.

## Network and assignment

Both checkpoints start from random weights. A local convolutional encoder and transformer produce operation and field labels, signs and two distributions over operation anchors. One pointer selects which operation owns a field. The other selects the earlier source of a linked value. Each pointer sees up to seven anchors including the plate. Learned order, type, distance and mention signals supplement the contextual token states.

The constrained decoder preserves the learned operation anchors and sign predictions. It also uses explicit field labels, the only operation in a sentence, and named source references to restrict possible assignments. These restrictions can determine a pointer choice directly on structured requests. The solver assigns one mention per required field, checks the evidence, converts lengths to millimetres and compiles the named graph. The trace retains the original pointer scores. They are uncalibrated. The lexical prefilter only rules out obviously unsuitable requests.

For the comparison, `constrained=False` removes the Gen-11 label and pointer restrictions. The shared assignment solver and evidence checks remain active in both conditions. A mismatch or refusal can occur even when the initial solid would have been valid. Neither reader generates arbitrary formulas in the initial request.

## Training and evaluation

The [generator](cadbench/model11_data.py) produces 2,560 synthetic descriptions with shuffled fields, delayed instructions, repeated operation types and earlier references. The paired fits share the vocabulary, data, seed, six epochs, batch size of 64, token masking, AdamW schedule and gradient clipping. Training supplies the operation anchors to the pointer heads. Evaluation predicts the anchors from text. The large run used four CPU threads and the small run used one. The comparison measures a single seed per size and cannot isolate width from depth.

The [corpus audit](results/gen11/corpus11.json) verifies the annotated graph and character spans for every request. It also builds each nominal solid with the CAD kernel. A successful build is insufficient to establish printability or behavior after every possible edit.

The [scaling comparison](results/gen11/scaling.json) uses 144 additional generated requests. For each feature count it samples 24 requests with familiar operation sequences and 24 with unseen sequences. It excludes exact training graphs and encoded inputs and repeats neither in the evaluation set. The wording templates and layout rules are shared with training. Several requests can share an operation order. These are limited tests of recombination within a known language.

| Exact editable graphs | 95,756 parameters | 1,055,332 parameters |
|---|---:|---:|
| Familiar operation orders, constrained | 72/72 | 72/72 |
| Unseen operation orders, constrained | 72/72 | 72/72 |
| All orders, constrained | 144/144 | 144/144 |
| All orders without the extra restrictions | 136/144 | 144/144 |
| Geometry subset, constrained | 12/12 | 12/12 |

The smaller reader refused eight requests when the explicit restrictions were removed. The larger one recovered all eight. With restrictions enabled, both sizes reached the ceiling on this test. A larger checkpoint therefore needs separate evidence on less structured wording before it can justify the additional inference cost. The 144 requests span 126 distinct operation sequences, including 54 distinct unseen sequences.

The training audit passed all 2,560 graphs. It includes 897 four-feature designs, 848 five-feature designs and 815 six-feature designs. Of these, 2,554 contain at least one live link. Local training took approximately 89 seconds for the small run and 395 seconds for the large run. The fits overlapped other jobs and used different thread counts, so these times only describe this machine.

The geometry subset uses the first two requests in each of the six strata before prediction. For each target it compares the original and one edited solid with an independent construction. The edit perturbs every independent parameter by a distinct amount. Only a prediction with an identical editable graph can inherit that check. All other scores count exact named graphs before solid validation.

## Reproduce

Follow [local setup](README.md#run-locally) and use the environment variables above. The audit and comparison use the published weights where applicable. The two training commands write separate checkpoints.

```sh
mkdir -p runs
"$py" -m cadbench.model11_train --size small --threads 1 --output runs/small11.pt
"$py" -m cadbench.model11_train --size large --threads 4 --output runs/large11.pt
"$py" -m cadbench.model11_audit --jobs 4 > runs/corpus11.json
cmp runs/corpus11.json results/gen11/corpus11.json
"$py" -m cadbench.scaling11 > runs/scaling11.json
cmp runs/scaling11.json results/gen11/scaling.json
"$py" -m unittest tests.test_model11
```

To try one reader independently in Python, call `cadbench.model11.predict(text, path)` with a checkpoint path. This API checks the program and evidence. Use the integrated proposal and review workflow for solid validation before export.
