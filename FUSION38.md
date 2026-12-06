# Spatial fusion and topology supervision

[Gen-38 overview](GEN38.md) · [Capture conventions](FIELD37.md)

This experiment trains one occupancy predictor across reviewed real meshes and procedural solids. It takes registered oriented surface samples and up to three orthogonal depth images. It returns a 32³ probability field in Z, X, Y order. The model can also return 128 latent tokens for downstream tasks. The field itself has no language input and makes no claim about editable design intent.

## Model and objective

The frozen Gen-37 predictor contributes a local material logit. Separate 3D convolutional encoders process 25 point features and 12 camera features per cell. The camera branch retains axis identity, local depth extrema and an explicit availability mask. Empty rays and unavailable cameras remain distinct. Both branches pool to 4³ tokens with shared spatial embeddings, separate modality embeddings and one four-head, width-32 transformer layer. A convolutional decoder combines this global context with local features and adds a correction to the clipped prior. Of 49,198 parameters, 42,541 receive gradients. Both domains update the same trainable weights.

Each seed trains two copies with identical initialization, prior and sampled batches. Both minimize binary cross entropy plus a quarter of soft Dice loss. The topology arm adds the mean absolute difference between predicted and true **local Euler contributions**. On the grid of occupied cell centres these count vertices minus edges plus squares minus cubes. Each cell is anchored at its lowest-index corner. Products of predicted probabilities approximate the expectation under independent occupancy. This discourages some broken connections and spurious cavities. It is sensitive to feature location and cannot guarantee matching topology. The evaluation independently counts components, tunnels and cavities on thresholded grids.

## Private study

Use trusted private releases and fresh private output directories. Keep all evidence, attribution, caches, checkpoints, identifiers, exported shapes and real results local. The CLI sets a restrictive umask. Retain the complete local evidence and credit files alongside derivatives. Checkpoint restrictions prohibit weight release and redistribution.

Prepare the dataset with chronological training batches, each containing training, roots, policy.json and reviewed Git evidence. Supply protected Commons releases and their review folders. The historical Git evaluation batch contains evaluation, evaluation-roots and evaluation-policy.json. Earlier training must appear in its exclusions and later training must exclude it. Preparation replays screening, checks identity separation and rejects repeated normalized meshes. If distinct training meshes have identical 32³ targets, it retains the earliest and records the rest as exclusions. A duplicate across splits or within evaluation stops the run. Keep the resulting manifest and cache together. Train only from this locally verified dataset and trusted matching Gen-37 study. A manifest digest detects changes relative to the stored checkpoint. It cannot authenticate a dataset obtained from someone else.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m cadbench.fusion38_prepare \
  --batch "$BATCH1" --batch "$BATCH2" --batch "$BATCH3" --batch "$BATCH4" \
  --evaluation "$COMMONS" "$COMMONS_REVIEWS" \
  --evaluation "$ORGANIC" "$ORGANIC_REVIEWS" \
  --git "$HISTORICAL_GIT" --output "$DATASET"
python -m cadbench.fusion38_train --dataset "$DATASET" --study "$GEN37_STUDY" \
  --output "$STUDY" --device cuda
python -m cadbench.fusion38_eval --dataset "$DATASET" --study "$STUDY" \
  --git "$LATER_GIT" --output "$FRESH" --device cuda
```

CPU is also supported. The training bank stores about 7.9 MB per shape on the chosen device. The fixed recipe uses seeds 3801 through 3803 and their corresponding Gen-37 priors. Each of 700 AdamW updates samples two real and two procedural designs with replacement and independently draws one of six capture conditions for each. The learning rate follows a cosine schedule from 0.003 to 0.00025. Gradient norm is capped at 2. No checkpoint selection uses evaluation scores.

Procedural generation draws 96 training and 18 held-out shapes from three existing families with new seeds. They include bored forms, curved vessels and thin fluted walls. The held-out designs measure within-family interpolation. The real comparison against Gen-37 is retrospective. Use the separate evaluation command only after freezing the study. It checks study and weight digests, replays the later release against exclusions including earlier evaluation and training, and rejects duplicate targets.

Scores use probability 0.5 and the same full, sparse, X, Y, Z and points-only conditions as Gen-37. The single-camera average combines X, Y and Z. The overall mean weights each of the six conditions equally, so single-camera observations contribute half. Repeated views and seeds share designs. Treat the number of distinct independent projects as the relevant sample size. Attention bypass measures inference sensitivity by skipping the entire transformer layer in the topology model. A separately trained convolution-only control would be needed to isolate the benefit of attention.

## Reconstruction

```sh
umask 077
python -m cadbench.fusion38 --weights "$STUDY/3801-topology.pt" \
  --observations "$CAPTURE" --output "$FIELD"
```

Use the [registered Gen-37 capture format](FIELD37.md). The archive is compatible with the advisory field-to-CAD converters. For feature extraction, call the loaded network with `return_features=True` to obtain logits and a batch × 128 × 32 tensor. Point tokens precede depth tokens, each ordered by Z, X and Y.

All tests assume the original registered box and surface points sampled around the entire object. Even points-only inputs retain this box. The benchmark simulates missing cameras after registration. Thin features may already be lost in the target grid. Verify topology, dimensions, mesh validity and editable behavior against independent evidence before using a reconstruction.

## Procedural comparison

Across 18 held-out generated shapes, six observation conditions and three seeds, the following means compare the same inputs. Exact topology requires matching all three grid counts.

| Model | Volume IoU | Exact grid topology |
|---|---:|---:|
| Frozen Gen-37 prior | 84.58% | 12.96% |
| Spatial fusion | 87.82% | 33.95% |
| Spatial fusion with local Euler loss | 88.15% | 35.19% |
| Euler model with attention bypassed | 87.60% | 29.94% |

Even the strongest row misses at least one count in most trials. Keep both objectives available for comparison. Test refinement around thin walls and apertures against source surfaces before increasing model size.
