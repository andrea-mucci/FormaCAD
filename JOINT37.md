# Joint reconstruction and channel editing

This experiment updates the shared attention layers, observation encoder, text embedding and both prediction heads together. It starts from the two [Gen-36 checkpoints](EDIT36.md), whose ancestors were trained locally from scratch. Each model still has 1,230,941 parameters. The experiment covers aligned fluted solids with three to eight lobes, one to three channels and canonical channel order. It does not train on private human answers or downloaded meshes.

## Training data

The deterministic generator rebuilds 2,304 earlier training shapes and adds 1,024 new ones. It keeps the earlier 64 calibration shapes and reserves 96 new test designs. Every generated mesh passes the existing mesh and Euler checks. Normalized mesh digests must be unique. Clean and degraded observations of a design remain in the same split.

* Clean input uses 2,048 oriented surface samples and six 64 × 64 depth views.
* Degraded input retains three axial views, drops the oblique views and uses 512 samples with independent 0.10 mm Gaussian jitter per coordinate. Axial images and normals remain exact. This is a controlled stress test with broad surface coverage. A real single-view scan would lose additional information.
* Six horizontal bands summarize the outer wall. A regularized angular fit separates centering and eccentricity from the higher harmonics that encode fluting. These features occupy spare columns of the point token. They use observed positions and normals only. The Gen-36 comparison receives the same observations through its original encoder.

There are 398 synthetic training instructions, 15 calibration phrases and 20 fresh test phrases covering five intents. Token sequences are disjoint, though the vocabulary and templates overlap. Unknown words trigger clarification. The model still needs broader language and independent human evaluation.

## Objective

Geometry tokens attend to observations. The instruction can attend to both geometry and text, without changing the inferred starting design. In addition to supervised losses on intent, channel state, lobe count and nine continuous parameters, the model learns from the intended edit result. It multiplies the probabilities of each state and action, then sums over the pairs producing the requested through count or a question. The negative log of this mass sends gradients to both predictions.

Each seed draws 88,000 shape and phrase pairs with replacement over 2,200 AdamW steps. Each batch includes eight examples per intent and randomly selects clean or degraded observations. The initial learning rate is 0.00012 with cosine decay and gradient clipping at 1. Temperature and the proposal threshold are fitted on both conditions of the calibration split. The original checkpoints retain their released calibration. Changes to features, data, training and calibration are evaluated together.

## Reproduction

Follow [Gen-36](EDIT36.md) to create both starting checkpoints. Use fresh private destinations and trusted local weights. The CPU interpreter also works with `--device cpu`. Numerical results can vary by hardware.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv-gpu/bin/python
"$py" -m cadbench.joint37_data --output runs/data37 --workers 3
"$py" -m cadbench.joint37 --root runs/data37 --prior runs/edit36 --output runs/models37 --device cuda
"$py" -m cadbench.joint37_agreement --root runs/data37 --prior runs/edit36 --models runs/models37
```

## Generate an editable draft

The new checkpoints use a separate schema to prevent silent omission of the wall features. Reconstruction accepts the original observation archive. With `--partial`, only oriented samples, axial depth planes, masks and pitch are required. Review the draft before issuing an edit. Add `--step` for optional solid export. A proposed edit rebuilds and checks the source before writing a separate revised recipe, observations and mesh. Disagreement produces a question when using the second checkpoint.

```sh
"$py" -m cadbench.joint37_generate reconstruct --weights runs/models37/joint-2901.pt \
  --observations runs/shapes35/shape-000000/observations.npz --output runs/draft37
"$py" -m cadbench.joint37_generate edit --weights runs/models37/joint-2901.pt \
  --agree-with runs/models37/joint-2902.pt --record runs/draft37/record.json \
  --observations runs/draft37/observations.npz --instruction 'open every channel' --output runs/revision37
```

## Reviewed editing and modality checks

On the 96 new designs, each checkpoint saw all 20 held-out instructions under both conditions. The table requires two checkpoints to agree on the action and resulting count, with a reviewed starting recipe. A wrong proposal includes acting when a question was required.

| Suite | Pair | Correct edits | Wrong proposals | Necessary questions | Missed edits |
|---|---|---:|---:|---:|---:|
| Fresh, clean | Gen-36 | 679 | 49 | 908 | 284 |
| Fresh, clean | Gen-37 | 976 | 0 | 944 | 0 |
| Fresh, degraded | Gen-36 | 695 | 48 | 910 | 267 |
| Fresh, degraded | Gen-37 | 976 | 0 | 944 | 0 |
| Previous confirmation | Gen-36 | 670 | 0 | 696 | 74 |
| Previous confirmation | Gen-37 | 722 | 0 | 696 | 22 |

The previous confirmation repeats 48 earlier shapes and 30 earlier test instructions. The new suite follows the training grammar closely. Neither suite establishes open-ended language reliability.

Masking inputs at inference on the clean suite shows what the trained pair uses. Removing the wall signature lowered mean lobe accuracy from 99.48% to 29.69%. Removing all camera tokens including mouth summaries lowered channel-state accuracy from 93.23% to 27.08%. Removing text lowered intent accuracy from 100% to 20% with unchanged geometry predictions. These are sensitivity checks outside normal input conditions.

## Reconstruction and inferred editing

Both fits ran locally on a GTX 1660 Ti with CUDA PyTorch. Training took 87 and 77 seconds respectively, excluding data preparation, calibration and evaluation. Rows average seeds 2901 and 2902 over the same 96 designs. IoU uses a shared 48³ grid per source and prediction, before numerical fitting. All 768 predicted meshes and 176 distinct reviewed edit recipes passed the mesh and expected genus checks against their own predicted counts. A valid solid can still have the wrong shape.

| Input | Version | IoU | Correct lobes | Correct channel state | Radius MAE | Height MAE |
|---|---|---:|---:|---:|---:|---:|
| Clean | 36 | 73.35% | 42.71% | 92.19% | 1.76 mm | 4.28 mm |
| Clean | 37 | 80.48% | 99.48% | 93.23% | 1.38 mm | 3.87 mm |
| Degraded | 36 | 66.09% | 25.00% | 76.56% | 2.50 mm | 6.06 mm |
| Degraded | 37 | 77.78% | 96.35% | 86.46% | 1.78 mm | 4.52 mm |

Using each model's own predicted source changes the result. These counts pool both seeds over 3,840 requests per row. A correct proposal requires exact starting channel counts and the requested final through count. This diagnostic does not check every edited dimension. Questions include both appropriate and unnecessary abstentions.

| Input | Version | Correct proposals | Wrong proposals | Questions |
|---|---|---:|---:|---:|
| Clean | 36 | 1,436 | 509 | 1,895 |
| Clean | 37 | 1,776 | 168 | 1,896 |
| Degraded | 36 | 1,157 | 783 | 1,900 |
| Degraded | 37 | 1,624 | 288 | 1,928 |

Keep source review enabled. The next useful target is detecting an uncertain starting recipe before proposing an edit. Test on newly reserved families and independently authored requests before extending the conclusions to real scans.
