# FormaCAD Gen-65 · Text to editable CAD

**Experimental drafts for human review. The language transfer gate failed.** [Run the design command](TEXT_DESIGN.md) · [Audit tracker](AUDIT_STATUS.md) · [Architecture goals](DESIGN_ARCHITECTURE.md)

Three from-scratch models generated the exact requested source graph on all 600 familiar-style designs and all 300 designs combining spiral relief, drains and a saucer. On **600 independently phrased synthetic requests, every model returned zero complete drafts**. The training vocabulary contained 139 entries. The unknown-token rate was 0% on familiar wording and held combinations, and 24.84% on rewording. The deterministic parser tied the transformer on all three design panels. Nearest-neighbour transfer with aligned dimensions did better on rewording, at the cost of 179 wrong drafts in 293 returns.

On 120 fresh synthetic requests across three seeds, broader training raised exact drafts from 1/360 (139 vocabulary entries, 19.13% unknown) to 227/360 (230 entries, 8.30% unknown). The review rule passed only 10/360. This follow-up remains experimental.

The result supports a bounded request language and linked editing. It does not show general language understanding, learned mechanical relationships, production readiness or superiority over the parser. Keep T1 separate. No previous weights or real or human material entered this training.

## What is learned, supplied and computed

* **Learned from scratch.** A 2,069,969-parameter text transformer uses a width of 192, a seven-token local convolution, four bidirectional blocks with six attention heads each, ten learned queries and a typed number-role head. Nine queries predict an operation set and one predicts whether to ask. Every visible number is represented by the same token. The model learns how to assign each number, including when to ignore a fixed pattern count. No visual encoder, target render, pretrained language model, external LLM, numerical fitter or hidden target is used at inference.
* **Supplied by the requester.** Source dimensions, units, pattern counts, signed twist and clearances. The number strings bypass the network. The decoder uses decimal conversion for centimetres. Exact copying says nothing about inferring a missing measurement. Matching a program requires all operations and every supplied parameter in the right field. An unfillable program is withheld.
* **Authored constraints.** The grammar selects the legal sequence with greatest independent-operation likelihood. Its 13 alternatives combine plate, drill, pocket, ring, seat, planter, spiral, drain and saucer. The plate compiler shares the earlier machining interface. The graph derives offsets, dependent diameters, tolerance limits and assembly placement. Ring and seat share height. The planter and saucer share wall and floor. Relief height, drain layout and lip geometry are fixed conventions. A named edit rebuilds the graph from its inputs.
* **Kernel and inspection.** CadQuery and OCCT execute a fixed interface. A separate inspector checks topology, placement, dimensions, interface gaps and sampled relief on in-memory solids and reopened STEP. The editable source is the graph. STEP is an exchange copy. No FreeCAD feature tree, motion simulation, slicing, durability or physical fit is claimed. Flat contact can obstruct planter drainage.

## Data and decision rules

The primary synthetic release contains **60,000 distinct requests**, including 17,000 unique complete designs per family and 3,000 each requiring clarification for omission, conflict or unsupported features. The 51,000 complete labels passed role, unit-copy and analytic geometry guards. Only the stated subset went through native construction. Sizes, signs, feature combinations, clause order, unit choice and value position vary. The generator and grammar remain related. No one should interpret the synthetic wording as a sample of new writers.

Training excludes the four-operation planter combination. It also reserves a residue class of plate lengths, ring heights and planter floors for the test panels. The training and 1,950 evaluation texts were disjoint. The 1,500 complete evaluation designs had no exact training match, including after rotating plate axes. Their 2,368 components had zero exact matches. The nearest check fixes operations, counts and signed twist and takes the maximum absolute difference in corresponding geometry parameters. It ignores fit tolerances and does not compare meshes. At 0.10 mm, zero whole designs and 84 components had neighbours, including 18 rings, 13 seats and 53 saucers. At 0.50 mm, 81 whole designs had neighbours. These similar components constrain generalization claims.

Before training we fixed the three final seeds, eight epochs, panels, controls, primary graph criterion, 95% confidence veto, risk curve, geometry sample and promotion rule. The local protocol binds source, ordered cases, training release and weights before prediction. All arms use the same cases. No post-selection among seeds. The gate requires every seed to reach 90% exact complete graphs on **each** positive panel and no wrong reviewed returns on any panel. The audit remains open even on a gate pass without independent evidence.

The six controls and stages below are for text. The older volume and solver benchmarks require scans and cannot score a prompt-only design.

1. Copy the first complete training graph regardless of input.
2. Copy the nearest training graph or its clarification label by TF-IDF cosine over normalized words and bigrams.
3. Reuse the same neighbour's operations. Align nearby words and units by maximum-weight assignment and bind the new quantities. Different counts or an unresolved binding trigger clarification.
4. Parse family and feature cues, then match the numbers to known engineering labels. The parser was developed against training wording.
5. Predict with the transformer, using a 0.5 learned ask threshold, grammar restriction and typed copies. This is the raw language result, before geometry or review. Any unresolved binding counts as withholding, including on negative cases.
6. Apply the review rule. Require familiar vocabulary, explicit and accounted quantities, supported features, valid geometry inputs and a minimum confidence of 0.95 across the selected ask, feature and role decisions. Confidence is uncalibrated. A review pass produces a proposal subject to kernel checks and manual inspection.

## Primary results

Each column identifies the encoder vocabulary size and unknown-token percentage for the input set. Counts include numbers normalized to a token and punctuation. They give a common reference for the parser and retrieval controls, which have different representations. Deterministic rows count each request once. Learned rows count three attempts per request. A refusal on a complete request is a failure. A returned draft on a must-ask request is wrong. A zero denominator means nothing was returned.

### Exact source graph on complete requests

| Method | Ordinary (139 / 0.00%) | Wording (139 / 24.84%) | Composition (139 / 0.00%) |
| --- | ---: | ---: | ---: |
| Fixed training graph | 0/600 | 0/600 | 0/300 |
| Nearest graph | 0/600 | 0/600 | 0/300 |
| Nearest + aligned numbers | 503/600 | 114/600 | 0/300 |
| Handwritten parser | 600/600 | 0/600 | 300/300 |
| Transformer + number copying | 1800/1800 | 0/1800 | 900/900 |
| Transformer + review rule | 1800/1800 | 0/1800 | 899/900 |

### Correctly withholding a design

| Method | Missing (139 / 0.00%) | Conflict (139 / 0.00%) | Unsupported (139 / 9.47%) |
| --- | ---: | ---: | ---: |
| Fixed training graph | 0/150 | 0/150 | 0/150 |
| Nearest graph | 25/150 | 16/150 | 45/150 |
| Nearest + aligned numbers | 147/150 | 150/150 | 61/150 |
| Handwritten parser | 150/150 | 150/150 | 53/150 |
| Transformer + number copying | 450/450 | 450/450 | 326/450 |
| Transformer + review rule | 450/450 | 450/450 | 450/450 |

### Wrong drafts among drafts returned on complete requests

| Method | Ordinary (139 / 0.00%) | Wording (139 / 24.84%) | Composition (139 / 0.00%) |
| --- | ---: | ---: | ---: |
| Fixed training graph | 600/600 | 600/600 | 300/300 |
| Nearest graph | 553/553 | 410/410 | 264/264 |
| Nearest + aligned numbers | 39/542 | 179/293 | 0/0 |
| Handwritten parser | 0/600 | 0/0 | 0/300 |
| Transformer + number copying | 0/1800 | 0/0 | 0/900 |
| Transformer + review rule | 0/1800 | 0/0 | 0/899 |

### Replication and uncertainty

| Panel | Vocab / OOV | Cases | Raw correct by seed | Reviewed correct by seed | Raw % [95% CI] | Raw minus parser, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 139 / 0.00% | 600 | 600 / 600 / 600 | 600 / 600 / 600 | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] |
| Wording | 139 / 24.84% | 600 | 0 / 0 / 0 | 0 / 0 / 0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Composition | 139 / 0.00% | 300 | 300 / 300 / 300 | 300 / 299 / 300 | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] |
| Missing | 139 / 0.00% | 150 | 150 / 150 / 150 | 150 / 150 / 150 | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] |
| Conflict | 139 / 0.00% | 150 | 150 / 150 / 150 | 150 / 150 / 150 | 100.00 [100.00, 100.00] | 0.00 [0.00, 0.00] |
| Unsupported | 139 / 9.47% | 150 | 101 / 109 / 116 | 150 / 150 / 150 | 72.44 [67.33, 77.33] | 37.11 [30.89, 43.78] |

### Risk and coverage

| Panel | Vocab / OOV | Attempts | 0 | 0.80 | 0.95 | 0.99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 139 / 0.00% | 1800 | 0/1800 | 0/1800 | 0/1800 | 0/1800 |
| Wording | 139 / 24.84% | 1800 | 0/0 | 0/0 | 0/0 | 0/0 |
| Composition | 139 / 0.00% | 900 | 0/900 | 0/900 | 0/899 | 0/894 |
| Missing | 139 / 0.00% | 450 | 0/0 | 0/0 | 0/0 | 0/0 |
| Conflict | 139 / 0.00% | 450 | 0/0 | 0/0 | 0/0 | 0/0 |
| Unsupported | 139 / 9.47% | 450 | 0/0 | 0/0 | 0/0 | 0/0 |

### STEP and dimension edits

| Method | Ordinary (139 / 0.00%) | Wording (139 / 24.84%) | Composition (139 / 0.00%) |
| --- | ---: | ---: | ---: |
| Fixed training graph | 0/60 | 0/60 | 0/20 |
| Nearest graph | 0/60 | 0/60 | 0/20 |
| Nearest + aligned numbers | 50/60 | 19/60 | 0/20 |
| Handwritten parser | 60/60 | 0/60 | 20/20 |
| Transformer + number copying | 180/180 | 0/180 | 60/60 |
| Transformer + review rule | 180/180 | 0/180 | 60/60 |

The uncertainty table uses seeds 6500, 6501 and 6502 in that order. The 95% pointwise intervals resample paired requests 2,000 times with all three seeds kept together. Intervals condition on those weights and these generators. Identical results across all requests produce degenerate bounds and do not rule out rare errors. In the risk table, cells give wrong drafts over returns at the stated confidence threshold with all other vetoes active. Coverage is returns divided by attempts.

On the wording panel (139 entries, 24.84% unknown), 1,644/1,800 raw attempts asked directly. The other 156 failed field binding. Every request contained an unknown token, so the review rule would also have rejected a correct draft. On unsupported inputs (139 entries, 9.47% unknown), the raw path proposed 124 wrong drafts across 71 distinct prompts. The review rule withheld all of them. Every unsupported prompt also included unfamiliar tokens. A vocabulary veto cannot distinguish novel wording from an unsupported feature.

### Interpreting the native checks

We took the first 20 complete requests per family on each positive panel, giving 140 distinct requests. A wrong or absent graph fails before construction. We counted measured pairs only once when several arms supplied the identical correct graph on one case. Of 140 selected requests, 99 had an exact draft from at least one arm. All 99 passed nominal construction, independent measurements and STEP reopen. All 99 also passed after adding 2 mm to plate length or to the source diameter and rebuilding with independently updated drawing requirements. The other 41 requests failed before execution. The transformer contributed 80 distinct verified pairs. Nearest-neighbour transfer supplied the other 19. The table counts every selected attempt, including pre-execution failures.

The inspector checks shell count, face inventory, Euler characteristic, circular profiles and positions, plate material volume, seat and ring gap limits, pot cavity and drain pattern. The analytic drawing comparison threshold is 0.0001 mm. The spiral check samples 45 surface points per rib against the signed twist and 2 mm relief profile, using a 0.01 mm radial threshold. These are inspection settings. They do not measure predicted precision or bound unsampled relief. A component can meet its geometric contract and still fail in use.

## Separate language experiment after the primary failure

We kept the primary model and all failed attempts. To test whether the same small architecture can use broader descriptions, we trained three new models from scratch. The follow-up kept the ordered design targets, issue categories, batch size, epoch count and seeds. It replaced 45,000 descriptions and left one quarter of each family and issue group unchanged. The new training generator was written without access to the primary evaluation text or the new test generator. It varies field names, prose, drawing notes, punctuation and order. The two releases share design rows. Counting paraphrases as additional designs would inflate the dataset.

The new vocabulary has 230 entries. For each training row, we replaced eligible words with the unknown token at a fixed 7% probability. We preserved numbers and units. The same 124,295 masked positions were used on every pass for all three seeds. This intervention combines changes to wording, vocabulary and masking. It cannot identify their separate contributions. Vocabulary growth adds 17,472 embedding parameters.

A separate generator written from the grammar and dimensions alone supplied 120 new complete requests and 60 must-ask requests. It had no access to the training descriptions, primary test wording or weights. This is a blinded synthetic comparison within the project. It is not a human-authored panel or independent external audit. Each family contributes 40 complete cases. All 13 operation combinations occur. The negatives include 20 omissions, 20 conflicts and 20 unsupported additions. A designated dimension ends in 0.05 mm, outside the training grid. We locked the sources, prompts and both model sets locally before scoring. The first 150 cases from each earlier positive panel are exposed regression checks only.

Use the same decision metrics and denominators as above. Each retrieval control indexes the unmasked descriptions for that arm. Each method sees only the request at prediction. This comparison measures exact graphs and refusals. It does not rerun solid checks on the second language panel. The paired change compares the new raw result to the original, in seed order 6500, 6501, 6502 with 2,000 paired request bootstrap draws. No model was selected for deployment from this comparison.

### Exact decisions, including correct refusals on the fresh must-ask subset

| Panel | Training | Vocab / OOV | Fixed graph | Nearest | Aligned | Parser | Transformer | Review rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh complete | primary | 139 / 19.13% | 0/120 | 0/120 | 57/120 | 33/120 | 1/360 | 0/360 |
| Fresh complete | variation | 230 / 8.30% | 0/120 | 0/120 | 63/120 | 33/120 | 227/360 | 10/360 |
| Fresh ask | primary | 139 / 19.47% | 0/60 | 11/60 | 49/60 | 54/60 | 180/180 | 180/180 |
| Fresh ask | variation | 230 / 8.98% | 0/60 | 8/60 | 48/60 | 54/60 | 167/180 | 180/180 |
| Exposed ordinary | primary | 139 / 0.00% | 0/150 | 0/150 | 125/150 | 150/150 | 450/450 | 450/450 |
| Exposed ordinary | variation | 230 / 0.00% | 0/150 | 0/150 | 120/150 | 150/150 | 450/450 | 446/450 |
| Exposed wording | primary | 139 / 24.07% | 0/150 | 0/150 | 31/150 | 0/150 | 0/450 | 0/450 |
| Exposed wording | variation | 230 / 14.51% | 0/150 | 0/150 | 25/150 | 0/150 | 82/450 | 0/450 |
| Exposed combination | primary | 139 / 0.00% | 0/150 | 0/150 | 0/150 | 150/150 | 450/450 | 450/450 |
| Exposed combination | variation | 230 / 0.00% | 0/150 | 0/150 | 0/150 | 150/150 | 450/450 | 430/450 |

### Wrong drafts over drafts returned

| Panel | Training | Vocab / OOV | Fixed graph | Nearest | Aligned | Parser | Transformer | Review rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh complete | primary | 139 / 19.13% | 120/120 | 100/100 | 15/72 | 1/34 | 0/1 | 0/0 |
| Fresh complete | variation | 230 / 8.30% | 120/120 | 114/114 | 29/92 | 1/34 | 21/248 | 0/10 |
| Fresh ask | primary | 139 / 19.47% | 60/60 | 49/49 | 11/11 | 6/6 | 0/0 | 0/0 |
| Fresh ask | variation | 230 / 8.98% | 60/60 | 52/52 | 12/12 | 6/6 | 13/13 | 0/0 |
| Exposed ordinary | primary | 139 / 0.00% | 150/150 | 141/141 | 14/139 | 0/150 | 0/450 | 0/450 |
| Exposed ordinary | variation | 230 / 0.00% | 150/150 | 141/141 | 18/138 | 0/150 | 0/450 | 0/446 |
| Exposed wording | primary | 139 / 24.07% | 150/150 | 102/102 | 38/69 | 0/0 | 0/0 | 0/0 |
| Exposed wording | variation | 230 / 14.51% | 150/150 | 118/118 | 65/90 | 0/0 | 22/104 | 0/0 |
| Exposed combination | primary | 139 / 0.00% | 150/150 | 131/131 | 0/0 | 0/150 | 0/450 | 0/450 |
| Exposed combination | variation | 230 / 0.00% | 150/150 | 128/128 | 0/0 | 0/150 | 0/450 | 0/430 |

### Paired change in exact raw decisions

| Panel | Vocab / OOV | Primary by seed | Vocab / OOV | Variation by seed | Change, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh complete | 139 / 19.13% | 0 / 0 / 1 | 230 / 8.30% | 76 / 83 / 68 | 62.78 [55.00, 70.56] |
| Fresh ask | 139 / 19.47% | 60 / 60 / 60 | 230 / 8.98% | 56 / 55 / 56 | -7.22 [-13.89, -2.22] |
| Exposed ordinary | 139 / 0.00% | 150 / 150 / 150 | 230 / 0.00% | 150 / 150 / 150 | 0.00 [0.00, 0.00] |
| Exposed wording | 139 / 24.07% | 0 / 0 / 0 | 230 / 14.51% | 32 / 25 / 25 | 18.22 [13.33, 24.00] |
| Exposed combination | 139 / 0.00% | 150 / 150 / 150 | 230 / 0.00% | 150 / 150 / 150 | 0.00 [0.00, 0.00] |

### What changed and where it failed

On the 120 fresh complete requests across three seeds, exact graphs rose from 1/360 (139 entries, 19.13% unknown) to 227/360 (230 entries, 8.30% unknown). The latter represents 63.06% of attempts, ahead of the parser at 27.50% and aligned retrieval at 52.50% on this synthetic sample. The variation model got 66/120 plate, 72/120 ring and 89/120 planter attempts exactly right. Of its 248 drafts, **21 swapped plate length and width** on ten different requests. The intended X and Y positions are part of the drawing contract, even if a rotated plate looks equivalent. The other 112 attempts produced no graph.

The review rule blocked all 21 swaps. It also blocked 217 correct interpretations. Of the 120 fresh complete requests, 116 contained unfamiliar tokens. Only 10/360 attempts passed review (230 entries, 8.30% unknown). On the fresh must-ask subset, the raw primary model withheld 180/180 (139 entries, 19.47% unknown). The variation model withheld 167/180 (230 entries, 8.98% unknown). All 13 incorrect proposals concerned unsupported additions. None passed review. The paired intervals show a loss in correct refusals alongside the gain on complete requests.

**Decision.** Neither release qualifies for automatic use. Keep the primary results as recorded. Use the follow-up as an experiment in language coverage. A useful next test would hold out writers, mark which words introduce unsupported features, and check explicit axis assignments before relaxing the vocabulary veto. Require evidence on both wrong proposals and useful returns. For the planter, add a verified path for water to escape under the base and test it physically before claiming working drainage.

## Compute and privacy

All six models were trained from scratch on RunPod. Each fit used 60,000 requests over eight epochs with batches of up to 256, 1,880 updates and 480,000 presentations. We used BF16 autocast on the A5000, AdamW with weight decay 0.01, gradient clipping at norm 1 and a one-cycle learning rate peaking at 0.0007 after 10% of the steps. The objective combines binary clarification loss, three times the mean operation loss on complete examples and cross entropy for supplied number roles on those examples. No scaling comparison or shared scan weights were involved.

| Release | Parameters per model | Vocabulary | Seed 6500 | Seed 6501 | Seed 6502 | Peak GPU memory reserved |
|---|---:|---:|---:|---:|---:|---:|
| Primary | 2,069,969 | 139 | 68.69 s | 70.35 s | 68.64 s | 1,004 MiB |
| Language variation | 2,087,441 | 230 | 75.01 s | 73.40 s | 73.38 s | 1,380 MiB |

Times cover the training loops. We ran one GPU at a time for two successive rentals. The combined training time was 429.46 seconds. The windows from local budget reservation through shutdown request were 331 s and 355 s, including provisioning, setup, downloads and local verification. Each used a temporary 85 GB disk at $0.012/hour and one RTX A5000 at $0.27/hour. The estimate over those windows was $0.054. The displayed credit balance fell by **$0.05** across both rentals. The account balances remain in the private ledger. The authorization was $12 total with an $11 shutdown threshold. No extra storage was attached.

Each worker received allowlisted source and environment declarations. It regenerated its own synthetic training release. The test generators, evaluation data, credentials, earlier checkpoints, private inventories, real meshes and human material stayed local. We compared the local and worker release receipts, verified all 14 output files by SHA-256, checked the training records and used restricted loading with tensor checks. Both workers were terminated. Temporary SSH overrides were removed. The final console showed zero GPUs, vCPUs, endpoints and stored GB, and **$0.00/hour**. No weights, training records or study manifests are in the commit.

## Verification

The clean local CPU suite passed all 2,000 tests with zero skips before the language follow-up. We then reran all 37 design tests, including the nine added for the follow-up. Final discovery found 2,009 tests. Ruff and the static review check passed. A separate local recount checked 19,500 primary decisions and 12,600 follow-up decisions against their targets. Primary drafts and controls agreed on the 450 repeated inputs. No evaluation panel was sent for training.

During a monitored interval spanning local evaluation and checks, 1,252 one-second CPU package readings had a 95th percentile of 99 °C and a peak of 100 °C. These measurements include concurrent local work. No system power setting was changed. F-46 remains open.

## Scan regression and audit scope

The historical [Gen-64](GEN64.md) report reproduced byte for byte from the retained scores for 5,940 attempts under its original source lock. This was a recount. We also reran T1 inference locally on the first 10 ordinary captures for each of the three checkpoints using the CPU build. All 30 proposal orderings and all 30 decoded operation, face and count sequences matched the stored CUDA results. None of the decoded programs was bitwise identical. The largest linear discrepancy was 0.286 mm on a counterbore. In 29/30 drafts every corresponding linear field differed by at most 0.01 mm. These are backend differences in raw drafts, with no reference to ground truth. We did not refit the scan panel or retrain T1. The scan findings remain open.

## Reproduction

Use this revision with the pinned CPU environment and the GPU lock on a separately authorized temporary RunPod only. Set `ROOT` to an absolute private directory outside the checkout. All data, weights, lock records and results must stay out of version control. The primary and follow-up studies have separate output folders. Fresh runs can differ across devices.

1. Prepare and validate the synthetic releases locally. The prepare actions never start a fit.

   ```bash
   umask 077
   export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
   python -m scripts.train_design "$ROOT/prepared" --prepare
   python -m scripts.train_variation "$ROOT/prepared-variation" --prepare
   python -m scripts.check_design_transfer near
   ```

2. Only on the authorized worker, install the GPU lock and use the necessary training sources. The training scripts regenerate data on the worker. They need no checkpoint or test files. The worker must provide its own Pod ID in the environment. The two commands below can run in separate sequential rentals. Each output directory must be new.

   ```bash
   python -m scripts.train_design "$WORK/primary" --temporary --train
   python -m scripts.train_variation "$WORK/variation" --temporary --train
   ```

3. Transfer the release receipt and the three pairs of checkpoint and JSON files into the matching private folder. Check every SHA-256 against its worker copy. Run the corresponding local verification before terminating each temporary worker. Verify zero remaining spend.

   ```bash
   python -m scripts.train_design "$ROOT/primary" --verify
   python -m scripts.train_variation "$ROOT/variation" --verify
   ```

4. Score locally. Use `--verify` with the same folders to recompute and compare against existing records. Outputs include an input lock, private per-case evidence and an aggregate summary. The two synthetic generators have no dependency on the evaluation modules.

   ```bash
   python -m scripts.design_benchmark "$ROOT/primary" "$ROOT/results"
   python -m scripts.design_transfer "$ROOT/primary" "$ROOT/variation" "$ROOT/language"
   ```

5. The optional scan regression requires the retained private Gen-64 study. Use the Gen-65 checkout for the CPU forward comparison. Run the full recount from a clean checkout of `a9ab051` with its original environment so its protocol binding remains intact.

   ```bash
   python -m scripts.check_design_transfer replay "$GEN64"
   # In the original Gen-64 checkout
   python -m scripts.report_selective "$GEN64"
   ```

6. [Create a draft and regenerate both parts](TEXT_DESIGN.md). Check the interpretation before trusting even an internally consistent STEP result.
