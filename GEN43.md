# Gen-43 | What the frozen editor can measure

**Decision. Keep automatic edits disabled. Defer scaling.** The editor still describes one family of fluted lofts. The numerical inverse solver knows that family. Neither the plate tools nor the general execution planner is connected to this model. No weights were updated, no model was enlarged and no cloud resources were used.

This review follows the independent audit of commit 71b71f2. The two existing feedback checkpoints each contain 12,397,423 parameters, including the frozen proposal network. A baseline radius regression uses only the 768 training captures. The controls also use training medians, modes and span standard deviations. No held-out shape contributes to those estimates.

## Does the raw network beat the controls?

Read **b** as the bounding-box control, **c** as nearest-neighbour retrieval, **d** as the neutral solver and **e** as the raw network. The same-family strict test requires the correct channel layout and errors no greater than 0.10 mm in both nominal radius and height. The independent test requires matching topology and end openings with all three spans within 0.50 mm.

* **Same family.** Against b and c the answer depends on the metric. The network wins on layout, genus and nominal radius. It loses on height to both. Against d it loses on all four. The raw network passes the strict joint test on 0/96 designs in each lineage. After solver refinement, both starting strategies pass on 96/96 in each lineage.
* **Independent OCCT families.** No win against b, c or d on joint success. Every rung scores 0/54. On Betti agreement alone e beats b and d but loses to c. Against b it improves only the Y span. Against c it loses on all spans. Row d returns measurable solids on just 36/54, so its conditional error is not a full-panel comparison.
* **Real meshes.** On digital solid topology, e has a higher point estimate than b, c and d. The paired 95% creator interval includes zero against b (+4.0 percentage points, −1.25 to +9.5). It excludes zero against c (+8.5, +2.25 to +14.75) and d (+13.5, +6.5 to +20.5). On section IoU, e beats c, falls slightly below b and scores slightly above d. Only the section difference against c excludes zero. Retrieval has lower error on all three spans. Both solver rows miss 70/400 attempts. The constant recipe has the highest section IoU of these six, illustrating why this forced representation is a poor general reconstruction method.

## Reading the measurements

* **Frozen controls a–c.** Training medians and categorical modes, the same constant with a percentile height and fitted radius, and nearest training recipe in standardized box-span space. No neural inference or solver contributes to their predictions.
* **After solver, d.** The generator-specific numerical search starts at the constant. It receives no neural prediction.
* **Raw network, e.** The frozen feedback editor includes a learned proposal, deterministic rendering and hand-engineered observation features. There is no subsequent inverse fit.
* **After solver, f.** The identical numerical search starts at e. This isolates initialization.
* **With supplied measurements.** No row receives target dimensions, true feature classes or a user drawing. The audit's historical 216/216 result within 0.001 mm used a supplied coefficient grid.
* **STEP round-trip.** No ladder row measures STEP serialization. The historical 30/30 within 0.01 mm checked registered solids after export and reopen.
* **Kernel-derived evidence.** OCCT constructs and tessellates independent references and returned solids, measures bounds and evaluates topology on that set. In-family scoring uses the original recipe scorer. Real scoring compares rasterized sections and digital topology. No physical part was measured.

All three ladders explicitly enabled historical priors for d–f. These include near-exact normal tests and a zero-base convention. The independent generator and sensor use neither shortcut. Disabling the opt-in leaves those estimators unavailable on that benchmark. The [shortcut inventory and sensor protocol](BENCH_V1.md) describe the remaining limitations.

All attempts count for success, topology and coverage. Missing predictions fail and abstain. Continuous errors require a measurable prediction, so each table gives measured and attempted counts. Matched comparisons against b use the same measurable cases on both sides. Repeated deterministic controls keep the pairing with two neural fits. They do not double the independent sample size. Diagnostic volume overlaps use different grids across protocols and should never be pooled.

Risk is the fraction wrong among acted-on cases. Each risk cell shows actual coverage / risk at a coverage ceiling. Ties stay together. A dash means undefined. These retrospective rankings use observable discrepancies and different correctness criteria by set. They authorize no action.

## Reconstruction ladders

### Same family

| Rung | Measured | Height MAE mm | Radius MAE mm | Exact layout | Exact genus | Diagnostic IoU48 |
|---|---:|---:|---:|---:|---:|---:|
| a · Frozen median | 192/192 | 21.9084 | 7.3460 | 0.1667 | 0.3542 | 0.4119 |
| b · Box + fitted radius | 192/192 | 0.3189 | 1.8604 | 0.1667 | 0.3542 | 0.6683 |
| c · Training neighbour | 192/192 | 2.4232 | 2.5808 | 0.1146 | 0.3021 | 0.6157 |
| d · After solver, neutral start | 192/192 | 0.0023 | 0.0026 | 1.0000 | 1.0000 | 0.9992 |
| e · Raw network | 192/192 | 3.3000 | 0.5925 | 0.8594 | 0.9010 | 0.8397 |
| f · After solver, network start | 192/192 | 0.0023 | 0.0026 | 1.0000 | 1.0000 | 0.9992 |

Paired MAE difference from b in mm. Negative favors the row. See the baseline report for remaining dimensions.

| Rung | Height pairs | Δ height | Radius pairs | Δ radius |
|---|---:|---:|---:|---:|
| a · Frozen median | 192/192 | 21.5895 | 192/192 | 5.4856 |
| b · Box + fitted radius | 192/192 | 0.0000 | 192/192 | 0.0000 |
| c · Training neighbour | 192/192 | 2.1043 | 192/192 | 0.7204 |
| d · After solver, neutral start | 192/192 | -0.3167 | 192/192 | -1.8578 |
| e · Raw network | 192/192 | 2.9811 | 192/192 | -1.2679 |
| f · After solver, network start | 192/192 | -0.3167 | 192/192 | -1.8578 |

Coverage / risk for layout and both dimensions within 0.10 mm, before native abstentions.

| Rung | ≤25% | ≤50% | ≤100% |
|---|---:|---:|---:|
| a · Frozen median | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| b · Box + fitted radius | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| c · Training neighbour | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| d · After solver, neutral start | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |
| e · Raw network | 0.2500 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| f · After solver, network start | 0.2500 / 0.0000 | 0.5000 / 0.0000 | 1.0000 / 0.0000 |

### Independent OCCT families

| Rung | Measured | XYZ span MAE mm | Exact Betti | Also caps | Joint pass | Diagnostic IoU48 |
|---|---:|---:|---:|---:|---:|---:|
| a · Frozen median | 54/54 | 20.9934 / 7.8083 / 30.4827 | 15/54 | 15/54 | 0/54 | 0.2173 |
| b · Box + fitted radius | 54/54 | 7.9424 / 15.7310 / 0.4557 | 15/54 | 15/54 | 0/54 | 0.3477 |
| c · Training neighbour | 54/54 | 4.1994 / 4.4657 / 4.4673 | 20/54 | 11/54 | 0/54 | 0.3017 |
| d · After solver, neutral start | 36/54 | 20.6334 / 14.4619 / 9.2353 | 14/54 | 10/54 | 0/54 | 0.3769 |
| e · Raw network | 54/54 | 11.2507 / 13.2490 / 8.4402 | 17/54 | 14/54 | 0/54 | 0.3272 |
| f · After solver, network start | 36/54 | 20.6337 / 14.4639 / 9.2353 | 14/54 | 10/54 | 0/54 | 0.3768 |

| Rung | Pairs with b | Δ XYZ MAE from b, mm |
|---|---:|---:|
| a · Frozen median | 54/54 | 13.0510 / -7.9227 / 30.0270 |
| b · Box + fitted radius | 54/54 | 0.0000 / 0.0000 / 0.0000 |
| c · Training neighbour | 54/54 | -3.7430 / -11.2652 / 4.0116 |
| d · After solver, neutral start | 36/54 | 12.5516 / 0.1246 / 8.7780 |
| e · Raw network | 54/54 | 3.3083 / -2.4820 / 7.9845 |
| f · After solver, network start | 36/54 | 12.5519 / 0.1266 / 8.7780 |

Coverage / risk for the joint pass, including the 0.50 mm limit on each axis.

| Rung | ≤25% | ≤50% | ≤100% |
|---|---:|---:|---:|
| a · Frozen median | 0.2407 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| b · Box + fitted radius | 0.2407 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| c · Training neighbour | 0.2407 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| d · After solver, neutral start | 0.2407 / 1.0000 | 0.5000 / 1.0000 | 0.6667 / 1.0000 |
| e · Raw network | 0.2407 / 1.0000 | 0.5000 / 1.0000 | 1.0000 / 1.0000 |
| f · After solver, network start | 0.2407 / 1.0000 | 0.5000 / 1.0000 | 0.6667 / 1.0000 |

### Real meshes forced into the recipe family

| Rung | Measured | XYZ span MAE, normalized | Exact digital topology | Section IoU |
|---|---:|---:|---:|---:|
| a · Frozen median | 400/400 | 18.5030 / 24.8530 / 41.3620 | 0.2750 [0.2150, 0.3400] | 0.3372 [0.3079, 0.3671] |
| b · Box + fitted radius | 400/400 | 3.8638 / 18.0343 / 0.3915 | 0.2750 [0.2150, 0.3400] | 0.2996 [0.2717, 0.3274] |
| c · Training neighbour | 400/400 | 9.5132 / 7.3009 / 11.1190 | 0.2300 [0.1700, 0.2900] | 0.2801 [0.2551, 0.3057] |
| d · After solver, neutral start | 330/400 | 10.0118 / 8.8195 / 8.5110 | 0.1800 [0.1300, 0.2350] | 0.2858 [0.2528, 0.3186] |
| e · Raw network | 400/400 | 10.7512 / 12.5738 / 14.9422 | 0.3150 [0.2550, 0.3750] | 0.2954 [0.2675, 0.3239] |
| f · After solver, network start | 330/400 | 10.0140 / 8.8511 / 8.5110 | 0.1775 [0.1275, 0.2325] | 0.2866 [0.2534, 0.3193] |

| Rung | Pairs with b | Δ XYZ MAE from b, normalized |
|---|---:|---:|
| a · Frozen median | 400/400 | 14.6392 / 6.8187 / 40.9706 |
| b · Box + fitted radius | 400/400 | 0.0000 / 0.0000 / 0.0000 |
| c · Training neighbour | 400/400 | 5.6494 / -10.7334 / 10.7275 |
| d · After solver, neutral start | 330/400 | 6.1399 / -8.9779 / 8.1470 |
| e · Raw network | 400/400 | 6.8874 / -5.4604 / 14.5507 |
| f · After solver, network start | 330/400 | 6.1422 / -8.9462 / 8.1470 |

Coverage / risk for digital topology. Intervals above resample creators.

| Rung | ≤25% | ≤50% | ≤100% |
|---|---:|---:|---:|
| a · Frozen median | 0.2500 / 0.7600 | 0.5000 / 0.7300 | 1.0000 / 0.7250 |
| b · Box + fitted radius | 0.2500 / 0.6800 | 0.5000 / 0.6800 | 1.0000 / 0.7250 |
| c · Training neighbour | 0.2500 / 0.6600 | 0.5000 / 0.7400 | 1.0000 / 0.7700 |
| d · After solver, neutral start | 0.2500 / 0.6800 | 0.5000 / 0.7300 | 0.8250 / 0.7818 |
| e · Raw network | 0.2500 / 0.6300 | 0.5000 / 0.6650 | 1.0000 / 0.6850 |
| f · After solver, network start | 0.2500 / 0.6800 | 0.5000 / 0.7300 | 0.8250 / 0.7848 |

## What each set tests

**Same family.** All 96 noisy designs at indices 10300000 through 10300095, crossed with two existing lineages. Known faceting, exact masks, normals and registration survive the noise. Exact layout checks channel and through counts. Genus checks through count alone. The [baseline report](BASELINES.md) includes per-parameter comparisons and paired uncertainty. The two anchor definitions were reconstructed with knowledge of the audit scores. Passing their tolerance is a regression check, with no claim of independent replication of an unpublished implementation.

**Independent families.** One frozen lineage, 18 plates, 18 turned parts and 18 shelled enclosures. All references are new OCCT solids. The acquisition perturbs normals by 2°, drops 5% of hit rays, moves the frame by 0.2 mm and 0.5°, and adds 0.10 mm depth noise. Sampled surface points still have idealized access. Geometry and sensor changes are confounded. Exact Betti agreement does not imply feature correspondence. Both solver rows lost 18 cases. Their conditional dimensional errors exclude those failures. See [paired span differences and family breakdown](BENCH_V1.md).

**Real recipe transfer.** The standing panel has 200 meshes from 200 creator groups. These are simulated observations of deposited meshes. Physical units are unverified. A favorable registration sets the estimated base to zero and the longest observed span to 60 unitless units. Digital topology compares component, tunnel and cavity counts on the cropped grid. The [real protocol](REAL_BENCH.md) documents selection, exclusions, paired span errors and cropping limitations. The panel is retrospective and frozen locally. Four meshes appeared in each checked previous evaluation release. No overlap was found with the 166 checked training keys.

## Real section heads

This separate task evaluates the four available section outputs. It cannot test recipe recovery. Each of 200 meshes contributes six conditions under two lineages, giving 2,400 observations per arm. All completed. Raw input is already the output of a frozen learned field. The question is whether a section head improves it. The interval resamples whole creators 10,000 times after averaging within mesh and creator.

* Raw input scored **0.7684** section IoU, 95% interval [0.7444, 0.7919]. Exact end-section topology was 34.13%.
* The parent scored 0.7547 [0.7277, 0.7807]. Exact end-section topology was 35.71%.
* The direct head scored 0.7532 [0.7262, 0.7792]. Exact end-section topology was 35.63%.
* The feedback head scored **0.7528** [0.7256, 0.7789]. Exact end-section topology was 35.75%.

**All three heads reduced section IoU.** The paired feedback difference was −0.0156 [−0.0222, −0.0098]. The topology difference was +1.63 percentage points [−0.17, +3.38], which is inconclusive. These intervals condition on the fitted checkpoints.

## Language and act/ask decisions

The repeated historical set is retired. It had 34 vocabulary entries and 0% token OOV. Its compatibility name remains available for replay. The replacement is a fixed, author-designed stress probe of five classes, including ask. It contains 20 short phrases disjoint from the training curriculum and retired set after tokenization. It provides no evidence about unconstrained conversation. Each phrase is paired with the same 96 noisy shapes and two lineages.

* **All phrases, vocabulary 34, token OOV 22/87 (25.29%), phrase OOV 10/20.** Raw intent was correct on 2,421/3,840. The guard proposed 884 edits, including 116 wrong proposals. It missed 1,116 requested actionable edits.
* **Known words, vocabulary 34, token OOV 0/49, phrase OOV 0/10.** Raw intent was correct on 1,920/1,920. Even here 116/884 proposals were wrong because acting also requires the correct starting layout and resulting through count.
* **Lexical shift, vocabulary 34, token OOV 22/38, phrase OOV 10/10.** Raw intent was correct on 501/1,920. The deployed guard asked on all 1,920, missing 984 actionable edits.

**Guarded risk curve, vocabulary 34, token OOV 25.29%, phrase OOV 50%, all 3,840 attempts.** At confidence floors 0, 0.50, 0.75 and 0.90, coverage was 884/3,840 and risk 116/884. At 0.95 it was 883/3,840 and 116/883. At 0.99 it was 866/3,840 and 115/866. Asking on everything has zero coverage and undefined risk. High confidence does not resolve geometry errors. The thresholds were inspected retrospectively.

## Audit disposition

“Resolved” applies to the specific measurement or reporting gap. An unchanged finding can have stronger evidence. No capability improvement was an objective of this generation.

* **F-01 · Unchanged.** The nine continuous parameters, nine channel states and six lobe counts still describe a single family. The separate planning and CAD tools remain disconnected from the editor.
* **F-02 · Unchanged capability.** The reused phrases are retired and the replacement reports OOV. The five-class intent head still has a vocabulary of 34. The new probe has 25.29% token OOV.
* **F-03 · Unchanged.** The neutral numerical fit recovers all 96 in-family layouts. Neural initialization adds no strict successes. The control is now measured.
* **F-04 · Unchanged.** The box statistic remains substantially better on height. Raw network height MAE is 3.3000 mm. The learned model does improve nominal radius over b and c. This comparison does not isolate mean pooling as the cause.
* **F-05 · Resolved for reporting.** Dimensional errors, topology, failures and abstention risk lead. Volume overlap remains a diagnostic for historical comparability. The anchor regression includes all 96 designs.
* **F-06 · Resolved for evaluation.** Three independent families and a standing real panel now supplement the same-generator split. All independent-family joint successes are zero.
* **F-07 · Unchanged in the estimator.** OCCT references, placement shifts and sensor perturbations remove several shortcuts from the new reference pipeline. Historical features require reported opt-in in the new comparisons. The inverse search still knows the fluted generator. Old entry points retain their replay behavior.
* **F-08 · Unchanged.** Real supervision remains end sections. The larger panel is evaluation-only. It supplies no native history, dimensional supervision or new human requests.
* **F-09 · Worse measured evidence.** The larger creator-balanced panel shows a negative paired section effect. This changes confidence in the conclusion. No weights changed.
* **F-10 · Unchanged.** With vocabulary 34 and token OOV 25.29%, the new confidence sweep still admits wrong edits. Keep human review mandatory for any proposal. These curves are descriptive and cannot certify a deployment threshold.
* **F-11 · Resolved for reporting.** [Scaling scenarios](SCALING39.md) are marked speculative. The earlier larger model did not establish a useful gain. No extrapolation is adopted as a training budget.
* **F-12 · Unchanged limits, broader evidence.** There are 96 same-family designs, 54 independent solids and 200 real creator groups. Only two existing lineages were available. Independent OCCT transfer uses one. Bootstrap intervals do not measure variation across newly trained models or arbitrary new families.
* **F-13 · Resolved for reporting.** Network, numerical fitting, supplied inputs and STEP checks have separate provenance. The real panel supports no millimetre claims.
* **F-14 · Unchanged in part.** [Package migration](PACKAGE.md) replaces the active flat import graph with named modules, removes single-letter module bindings, adds parity tests, CI and a GPU version lock. The 172 migrated implementations still span many historical experiments. Multiple schemas, loaders and legacy entry points remain.
* **F-15 · Unchanged in part.** [Tracked commands](REPRODUCTION.md) cover the shared Gen-42 stages and verification. The current comparisons have parameterized entry points. Historical private inputs remain necessary. Earlier run directories have not all been independently reconstructed.
* **F-16 · Unchanged collection skew.** The standing panel uses 200 distinct creator groups from the evaluation-only pool. This addresses evaluation concentration. Original creator skew and ambiguous physical scales remain in the source inventory.

The review retains the split and usage checks (F-17), restricted weight loading and isolated execution (F-18), and deterministic geometry verification (F-19). These controls do not establish general CAD competence.

## Reproduction and checks

Use [package setup](PACKAGE.md) and [tracked historical verification](REPRODUCTION.md). The current measurement commands are in [in-family controls](BASELINES.md), [independent families](BENCH_V1.md) and [standing panel](REAL_BENCH.md). Keep all local inputs, per-case outputs, panel membership and weights outside Git. The renderer consumes the three local aggregate reports in that order. For the real input use the recipe ladder summary. The separate section result comes from the sections summary.

```sh
umask 077
python -m formacad.eval.language "$SHARED_STUDY" --legacy-registered-features
python -m formacad.eval.report "$IN_FAMILY" "$INDEPENDENT" "$REAL_LADDER"
```

All 1,404 distinct CPU tests passed across the sharded suite and supplementary runs. The count was checked against fresh discovery. Ruff passed. Hosted GitHub Actions has not run. The GPU environment is version-pinned for Linux and CPython 3.14. The lock does not contain independent hashes for every wheel.

The fixed-seed pre-migration reference and all 172 compatibility imports passed before archival. The in-family and independent-family replays produced byte-identical aggregate reports after migration. The language replay also matched exactly. The real verifier reconstructed both summaries from private evidence and checked the panel and input hashes. One real case was additionally rerun through the migrated imports. The historical shared-study verifier passed after storage relocation.

Only aggregate findings and public synthetic fixtures accompany the implementation. The original repository already contained public demonstration weights. No new weights, private records, panel membership or private manifests are included.

The next useful experiment is a crossed evaluation of family shift and sensor shift with the weights still frozen. Keep the six controls, the same creator panel and a separate unexamined confirmation set. Do not use repeated panel feedback to claim fresh generalization.
