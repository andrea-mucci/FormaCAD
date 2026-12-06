# Family transfer under matched acquisition

This diagnostic reuses the frozen Gen-42 feedback editor and the [six Gen-43 controls](BASELINES.md). It compares two acquisition conditions for each of 24 OCCT-built references. It adds no training examples, editable operations or learned parameters. The references previously appeared in evaluations. Treat the results as retrospective.

## Findings

**Clean input alone did not solve family transfer.** All six rungs scored zero joint successes on the 18 independent solids in both conditions. The raw network scored zero joint successes across all 48 captures. Its Betti matches fell from 3/6 to 1/6 on fluted parts and from 11/18 to 5/18 on independent parts.

**After solver refinement**, both initializations passed 5/6 clean fluted cases and 1/6 perturbed fluted cases. The paired change was −66.7 percentage points, with a six-block descriptive interval of −100 to −33.3 points. Each solver row lost one independent prediction per condition. These four failures count in the 288 total attempts. The independent joint score was already at zero in clean conditions, so its unchanged value cannot establish sensor robustness.

The results support separate work on representing more shapes and on recovering pose and dimensions under observation error. The small reused sample cannot establish how large either improvement would be. Keep independent confirmation designs untouched while making architectural decisions.

## Protocol

Six blocks each contain one fluted loft, plate, turned part and shelled enclosure. The fluted references are the first six Gen-42 held-out designs, starting at index 10300000. Each independent family uses its first six [bench_v1](BENCH_V1.md) designs. A test pins the full specification digest. The archived benchmarks are unchanged.

Both conditions explicitly supply **nominal registration at a zero base** to every family by placing the references there before observation. This removes the earlier between-family difference in placement. The historical estimators retain near-exact normal tests, the known base convention and generator-specific inverse search under a required opt-in. No target dimensions or feature labels are supplied. No STEP round-trip contributes. OCCT constructs, measures and tessellates every reference and every scored proposal. The historical estimators may render their own intermediate proposals internally.

The first frozen feedback lineage supplies e and initializes f. The neutral start for d is a. The unchanged training controls use the original 768 recipes and noisy training captures. No fitting uses evaluation labels. Clean and perturbed captures share the same 512 area-weighted surface samples, nominal camera frame, pitch and three 64 × 64 view directions. The camera center and padded extent are quantized to 5 mm. Surface samples include occluded surfaces. This is an idealized observation model.

* Clean uses the nominal pose, triangle normals and visible depths directly.
* Perturbed applies the same random rigid transform to the points and rendered surface, rotates normals with the surface and then perturbs them by 2°. The registration transform is 0.5° and 0.2 mm. Each view drops 5% of hit rays and adds Gaussian depth noise with standard deviation 0.10 mm to the rest. The estimator receives no correction. Surface points have no independent range noise.
* The pose draw is shared across families in a block. These perturbations are a bundle. This comparison cannot assign their effect to a single component.

## Interpreting the tables

Each rung has 48 attempts across the two conditions. The pooled independent group gives equal weight to its three families. Counts always divide by all attempted cases. Failed estimates count as incorrect and abstain. Reference failures abort the run. The aggregate file also reports each independent family separately.

Measured XYZ errors use the OCCT bounding-box spans. The paired difference subtracts the box control on common measurable cases, so negative favors the row. Betti agreement compares component, tunnel and cavity counts on valid single-shell solids. The cap check also matches inner-wire counts at both Z extremes. Joint success requires both checks and all three span errors within 0.50 mm. Neither check proves full geometric equivalence or usable design intent.

The coverage column reports the largest tied prefix at or below 50% coverage, then joint failure risk among those accepted. Confidence ranks observed versus rendered depth agreement, including silhouette mismatch. A dash denotes an undefined value. Full risk curves are in the local file. No edits execute.

Sensor effects subtract clean from perturbed success fractions within a family group. Family gaps subtract fluted from the independent average under a common sensor. Interaction subtracts the fluted sensor effect from the independent sensor effect. The 95% descriptive intervals resample six whole blocks 5,000 times with seed 440501, preserving both observations and the shared pose. With six fixed blocks and one checkpoint, even a zero-width interval is weak evidence about future designs. The family gap includes differences in part scale, feature mix and representability.

## Reproduce locally

Use the project CPU environment. Supply the original synthetic dataset, the frozen feedback checkpoint from seed 4201 and a new output path outside the checkout. The runner checks the training split, checkpoint metadata and input digests. It writes aggregate JSON and optionally prints six-row Markdown comparisons.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m formacad.eval.crossed --dataset "$DATASET" --weights "$FIT_ONE" \
  --allow-legacy-priors --workers 4 --output "$REPORT" --tables
python -m unittest tests.test_crossed
```

## Results

### Fluted, clean

| Rung | Measured | XYZ MAE mm | Pairs with b | Δ XYZ MAE mm vs b | Betti | Also caps | Joint | Coverage / risk ≤50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · Frozen median | 6/6 | 14.4501 / 22.9576 / 18.0017 | 6/6 | 5.9504 / 9.9235 / 18.0017 | 1/6 | 1/6 | 0/6 | 0.5000 / 1.0000 |
| b · Box + fitted radius | 6/6 | 8.4997 / 13.0341 / 0.0000 | 6/6 | 0.0000 / 0.0000 / 0.0000 | 1/6 | 1/6 | 0/6 | 0.5000 / 1.0000 |
| c · Training neighbour | 6/6 | 4.3448 / 1.8911 / 1.8909 | 6/6 | -4.1548 / -11.1430 / 1.8909 | 3/6 | 0/6 | 0/6 | 0.5000 / 1.0000 |
| d · After solver, neutral start | 6/6 | 0.1462 / 0.1676 / 0.0000 | 6/6 | -8.3535 / -12.8665 / 0.0000 | 5/6 | 5/6 | 5/6 | 0.5000 / 0.3333 |
| e · Raw network | 6/6 | 2.4586 / 2.6893 / 4.0836 | 6/6 | -6.0411 / -10.3448 / 4.0836 | 3/6 | 3/6 | 0/6 | 0.5000 / 1.0000 |
| f · After solver, network start | 6/6 | 0.1462 / 0.1676 / 0.0000 | 6/6 | -8.3535 / -12.8665 / 0.0000 | 5/6 | 5/6 | 5/6 | 0.5000 / 0.3333 |

### Fluted, perturbed

| Rung | Measured | XYZ MAE mm | Pairs with b | Δ XYZ MAE mm vs b | Betti | Also caps | Joint | Coverage / risk ≤50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · Frozen median | 6/6 | 14.4501 / 22.9576 / 18.0017 | 6/6 | 5.9975 / 9.9738 / 17.5700 | 1/6 | 1/6 | 0/6 | 0.5000 / 1.0000 |
| b · Box + fitted radius | 6/6 | 8.4525 / 12.9838 / 0.4317 | 6/6 | 0.0000 / 0.0000 / 0.0000 | 1/6 | 1/6 | 0/6 | 0.5000 / 1.0000 |
| c · Training neighbour | 6/6 | 4.3448 / 1.8911 / 1.8909 | 6/6 | -4.1077 / -11.0928 / 1.4592 | 3/6 | 0/6 | 0/6 | 0.5000 / 1.0000 |
| d · After solver, neutral start | 6/6 | 0.3220 / 0.6406 / 0.0611 | 6/6 | -8.1305 / -12.3432 / -0.3705 | 4/6 | 4/6 | 1/6 | 0.5000 / 0.6667 |
| e · Raw network | 6/6 | 0.8758 / 2.9212 / 3.9688 | 6/6 | -7.5767 / -10.0626 / 3.5372 | 1/6 | 1/6 | 0/6 | 0.5000 / 1.0000 |
| f · After solver, network start | 6/6 | 0.3224 / 0.6405 / 0.0611 | 6/6 | -8.1301 / -12.3433 / -0.3705 | 4/6 | 4/6 | 1/6 | 0.5000 / 0.6667 |

### Independent, clean

| Rung | Measured | XYZ MAE mm | Pairs with b | Δ XYZ MAE mm vs b | Betti | Also caps | Joint | Coverage / risk ≤50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · Frozen median | 18/18 | 21.9958 / 7.9455 / 31.0277 | 18/18 | 13.7353 / -7.4125 / 31.0277 | 5/18 | 5/18 | 0/18 | 0.5000 / 1.0000 |
| b · Box + fitted radius | 18/18 | 8.2605 / 15.3580 / 0.0000 | 18/18 | 0.0000 / 0.0000 / 0.0000 | 5/18 | 5/18 | 0/18 | 0.5000 / 1.0000 |
| c · Training neighbour | 18/18 | 3.3715 / 3.3418 / 4.8191 | 18/18 | -4.8890 / -12.0162 / 4.8191 | 7/18 | 6/18 | 0/18 | 0.5000 / 1.0000 |
| d · After solver, neutral start | 17/18 | 22.6046 / 17.1386 / 10.6229 | 17/18 | 14.2959 / 1.2234 / 10.6229 | 9/18 | 7/18 | 0/18 | 0.5000 / 1.0000 |
| e · Raw network | 18/18 | 10.2255 / 12.3232 / 12.8069 | 18/18 | 1.9650 / -3.0348 / 12.8069 | 11/18 | 8/18 | 0/18 | 0.5000 / 1.0000 |
| f · After solver, network start | 17/18 | 22.5901 / 17.1712 / 10.6229 | 17/18 | 14.2813 / 1.2560 / 10.6229 | 9/18 | 7/18 | 0/18 | 0.5000 / 1.0000 |

### Independent, perturbed

| Rung | Measured | XYZ MAE mm | Pairs with b | Δ XYZ MAE mm vs b | Betti | Also caps | Joint | Coverage / risk ≤50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a · Frozen median | 18/18 | 21.9958 / 7.9455 / 31.0277 | 18/18 | 13.8324 / -7.5114 / 30.5305 | 5/18 | 5/18 | 0/18 | 0.5000 / 1.0000 |
| b · Box + fitted radius | 18/18 | 8.1634 / 15.4569 / 0.4972 | 18/18 | 0.0000 / 0.0000 / 0.0000 | 5/18 | 5/18 | 0/18 | 0.5000 / 1.0000 |
| c · Training neighbour | 18/18 | 3.3083 / 3.8729 / 4.8048 | 18/18 | -4.8551 / -11.5840 / 4.3076 | 7/18 | 6/18 | 0/18 | 0.5000 / 1.0000 |
| d · After solver, neutral start | 17/18 | 22.0773 / 16.1962 / 10.6535 | 17/18 | 13.8573 / 0.1906 / 10.1479 | 10/18 | 7/18 | 0/18 | 0.5000 / 1.0000 |
| e · Raw network | 18/18 | 10.1741 / 12.2095 / 8.8338 | 18/18 | 2.0107 / -3.2474 / 8.3365 | 5/18 | 5/18 | 0/18 | 0.5000 / 1.0000 |
| f · After solver, network start | 17/18 | 22.0704 / 16.1951 / 10.6535 | 17/18 | 13.8504 / 0.1895 / 10.1479 | 10/18 | 7/18 | 0/18 | 0.5000 / 1.0000 |

### Paired effects on Betti agreement

| Rung | Fluted sensor | Independent sensor | Clean family gap | Perturbed family gap | Interaction |
|---|---:|---:|---:|---:|---:|
| a · Frozen median | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.1111 [-0.2778, 0.4444] | 0.1111 [-0.2778, 0.4444] | 0.0000 [0.0000, 0.0000] |
| b · Box + fitted radius | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.1111 [-0.2778, 0.4444] | 0.1111 [-0.2778, 0.4444] | 0.0000 [0.0000, 0.0000] |
| c · Training neighbour | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | -0.1111 [-0.5556, 0.3333] | -0.1111 [-0.5556, 0.3333] | 0.0000 [0.0000, 0.0000] |
| d · After solver, neutral start | -0.1667 [-0.5000, 0.0000] | 0.0556 [0.0000, 0.1667] | -0.3333 [-0.6667, -0.0000] | -0.1111 [-0.3333, 0.1111] | 0.2222 [0.0000, 0.6667] |
| e · Raw network | -0.3333 [-0.6667, 0.0000] | -0.3333 [-0.5556, -0.1111] | 0.1111 [-0.4444, 0.6111] | 0.1111 [-0.2778, 0.3889] | 0.0000 [-0.5000, 0.5556] |
| f · After solver, network start | -0.1667 [-0.5000, 0.0000] | 0.0556 [0.0000, 0.1667] | -0.3333 [-0.6667, -0.0000] | -0.1111 [-0.3333, 0.1111] | 0.2222 [0.0000, 0.6667] |

### Paired effects on joint success

| Rung | Fluted sensor | Independent sensor | Clean family gap | Perturbed family gap | Interaction |
|---|---:|---:|---:|---:|---:|
| a · Frozen median | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| b · Box + fitted radius | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| c · Training neighbour | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| d · After solver, neutral start | -0.6667 [-1.0000, -0.3333] | 0.0000 [0.0000, 0.0000] | -0.8333 [-1.0000, -0.5000] | -0.1667 [-0.5000, 0.0000] | 0.6667 [0.3333, 1.0000] |
| e · Raw network | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| f · After solver, network start | -0.6667 [-1.0000, -0.3333] | 0.0000 [0.0000, 0.0000] | -0.8333 [-1.0000, -0.5000] | -0.1667 [-0.5000, 0.0000] | 0.6667 [0.3333, 1.0000] |
