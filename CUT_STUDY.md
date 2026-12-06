# Recognition of independent circular cuts

**Keep nearest-region retrieval as a control.** Both small attention fits classified every held-out design in this narrow family. Nearest-neighbour retrieval did equally well. This result gives no reason to scale the network. The study proposes feature labels for review. It cannot determine full dimensions, recover design intent or authorize an edit.

## Private synthetic release

[Generation](formacad/data/compound_examples.py) adds 736 editable nominal programs and 736 paired six-view captures, containing 1,840 cuts. There are 512 training designs, 96 validation designs and 128 test designs. Every split balances box versus cylindrical stock crossed with two versus three cuts. Each upright part has independent vertical circular cuts separated along X, with variable Y, size, depth and world translation. Each cut may be blind or through, with or without a concentric counterbore. The spacing prevents most overlap and makes sorting easy. This is a single generator with different seeds across splits.

The [compound kernel](COMPOUND_STOCK.md) checks each OCCT solid before tessellation. [Opposing views](OPPOSING.md) use a common perturbed frame, automatic framing, 5% dropout and 0.10 mm simulated depth noise. Only camera fields and masked rays are retained with the reference program. There are no scans, creators, text labels or external design files. The release checks every recipe, checksum, image schema, duplicate observation and normalized profile key. The latter ignores translation, global scale, offsets, shoulder depth and ordering, also screening the 72 earlier compound fixtures. A collision aborts the release. Similar profiles remain possible. Single-cut axial examples are structurally distinct. No design from the standing real panel enters this experiment.

## What the network sees

The [detector](formacad/models/cut_recognition.py) uses the top and bottom masks and top depth. It assumes a convex outer footprint and fits a dominant cap plane. It segments recesses and joint missing rays, drops components smaller than five pixels and orders the remainder by observed X. There is no reference crop or supplied cut count. Segmentation is deterministic. Near-tied centers, missing rays, arbitrary orientation and nonconvex outlines can invalidate these assumptions.

Each token contains area, equivalent radius, return fractions, peak support and depth quantiles. A two-layer, four-head transformer with 32 hidden channels predicts one of four profile classes per observed region. Both 17,572-parameter models started from scratch on CPU. Seeds 4601 and 4602 used AdamW, batch size 32 and learning rate 0.002. Minimum validation cross-entropy selected epoch 40 of 40 for both. Supervision requires equal observed and reference counts for positional matching. All 512 training and 96 validation examples qualified. Release integrity checks read every split. Only training records enter gradients and retrieval. Test outcomes never select checkpoints.

## Held-out evidence

The primary outcome requires the exact count and all ordered through and counterbore flags. Genus is the number of through cuts in this restricted connected stock family. Correct genus alone misses blind cuts and shoulders. Neither metric checks placement or dimension. No precision, STEP or language claim follows. Rungs adapt the six controls to discrete classification. The constant is the training mode. The simple proxy thresholds area-derived radius and rear misses. Retrieval copies each closest standardized training token. The solver thresholds joint misses and floor evidence. Its hybrid accepts a learned label only near a rule boundary. The raw network row includes deterministic token extraction.

| Rung | Missing | Exact signature | Correct genus | Coverage / risk at ≤50% |
|---|---:|---:|---:|---:|
| a · Modal training signature | 0/128 | 10/128 | 67/128 | 0.0000 / — |
| b · Footprint radius and rear mask | 0/128 | 95/128 | 127/128 | 0.5000 / 0.0781 |
| c · Nearest training regions | 0/128 | 128/128 | 128/128 | 0.5000 / 0.0000 |
| d · Depth solver | 0/128 | 125/128 | 128/128 | 0.1406 / 0.0000 |
| e · Raw network on detected regions | 0/256 | 256/256 | 256/256 | 0.5000 / 0.0000 |
| f · After solver with learned tie-break | 0/256 | 250/256 | 256/256 | 0.1406 / 0.0000 |

Every design counts. Learned rows repeat each design for two fits. A missing prediction fails both outcomes. The local report retains the complete risk curve with equal scores kept together. The displayed point maximizes coverage up to half of attempts. Risk is the fraction of wrong signatures among accepted predictions. Scores use constant confidence, minimum threshold margin, worst neighbour distance, minimum solver margin, minimum softmax confidence or the same solver margin, respectively. These rankings have no deployment calibration.

The raw network gained 25.78 percentage points over b (95% interval 18.75 to 33.59), tied c on every design, and gained 2.34 points over d (0 to 5.47). The solver missed three of 64 three-cut designs. The hybrid retained those errors in both fits. Intervals resample 128 paired designs 10,000 times after averaging fits per design. A zero observed difference on a saturated panel does not establish equivalence on future designs. Reserve fresh layouts for further changes.

## Reproduction

Use the project CPU environment. Set `PRIVATE` to a local directory outside version control with fresh destinations. The first two commands create private artifacts. Verification reloads restricted checkpoints, replays inference and checks case evidence and aggregates exactly under the same environment. It does not retrain or authenticate third-party files.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.data.compound_examples "${PRIVATE:?}/data" --workers 3
python -m formacad.eval.cut_study "$PRIVATE/data" "$PRIVATE/study"
python -m formacad.eval.cut_study "$PRIVATE/data" "$PRIVATE/study" --verify
python -m unittest tests.test_cut_study
```

Keep programs, captures, release hashes, weights, predictions and manifests local. Share aggregate results only.
