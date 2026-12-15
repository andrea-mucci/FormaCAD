# FormaCAD Gen-69 · Dimension accuracy and shaft assemblies

**Keep Gen-67 as the reference. Gen-69 remains experimental.** Its raw predictions improved, especially on shafts. The complete system returned fewer useful designs. Every draft still needs human review.

[Design from text](TEXT_DESIGN.md) · [Inspect and edit a shaft](MECHANISM.md) · [Audit tracker](AUDIT_STATUS.md) · [Reproduction](#reproduction)

## What a user would receive

On **192 new, complete synthetic requests**, the locked three-model vote forwarded **33 correct drafts (17.19%)** for review. Gen-68 forwarded **53 (27.60%)** on the same requests. The change was **−10.42 percentage points** with a paired 95% interval of **−16.15 to −4.69**. Gen-69 withheld 159 valid requests. Neither vote forwarded a wrong draft on this panel. Both withheld all 192 requests that required clarification. The Gen-68 vocabulary had 457 entries, with 1.39% unknown tokens on complete requests and 1.61% on negatives. Gen-69 had 494 entries, with 1.33% and 1.31% unknown respectively.

| New complete requests | Gen-68 | Gen-69 | Unknown tokens, 457 / 494 entries |
| --- | ---: | ---: | ---: |
| Exact raw graphs across three runs | 476/576 (82.64%) | 547/576 (94.97%) | 1.39% / 1.33% |
| Exact assignments of supplied values, including missed fields in the denominator | 3,548/4,320 (82.13%) | 4,083/4,320 (94.51%) | 1.39% / 1.33% |
| Exact raw shaft graphs | 204/288 (70.83%) | 262/288 (90.97%) | 0.95% / 0.95% |
| Shaft drafts forwarded correctly by the vote | 10/96 | 12/96 | 0.95% / 0.95% |
| Planter drafts forwarded correctly by the vote | 16/48 | 0/48 | 2.68% / 2.43% |

**With supplied measurements.** Gen-69 correctly assigned 2,372 of 2,592 required shaft values, up from 1,920 (457 and 494 entries, both 0.95% unknown). Across all families it assigned 4,087 values to fields in matching programs. Four assignments were wrong, two housing lengths and two housing wall thicknesses. The other 233 required fields had no matching assignment. The vote retained only 212 of 1,440 required values, all correct (494 entries, 1.33% unknown). This tests whether the program uses the right number in the right place. It gives no evidence of manufacturing precision.

**Raw network.** On shafts (457 and 494 entries, both 0.95% unknown), the change in exact graphs was +20.14 points [11.81, 29.17]. Incorrect drafts fell from 12 to two. The three seeds recovered 92, 86 and 84 of 96 graphs. Two missed the 90% requirement. After voting the gain was only +2.08 points [0.00, 6.25]. On the earlier Gen-68 shaft wording the vote improved from 4/48 to 19/48 (457 entries at 0.36% unknown, 494 at 0.18%). Neither generation returned any of the 48 earlier Gen-67 shaft requests, even before review (457 and 494 entries, both 1.17% unknown). The promotion rule failed on the oldest shafts, the per-seed requirement and the primary comparison.

## Why the vote held back correct work

- **Component labels.** Of 96 complete shafts, 40 failed the housing length check, 32 triggered unfamiliar wording, six had disagreement and six triggered a repeated housing wall warning (494 entries, 0.95% unknown). Of 48 planters, 28 triggered unfamiliar wording, 12 fell below the confidence threshold and eight had disagreement (494 entries, 2.43% unknown). These are the first reported reasons. Removing one check can expose another.
- **Confidence.** Gen-68 used 0.8. For Gen-69, 0.999 was the only eligible threshold. Each lower setting allowed one incorrect draft on development data (494 entries, 2.34% unknown). On the new 384 requests, lowering it to 0.8 would have sent 57 correct drafts and two incorrect ones. Even 0.99 would have sent one incorrect draft (494 entries, 1.32% unknown). The threshold is a decision rule. It gives no guarantee of calibrated accuracy.
- **Clarification.** Raw wrong drafts on negatives fell from 52/576 to 33/576 (457 entries, 1.61% unknown to 494 entries, 1.31%). All 33 missed an unsupported feature. Five survived individual review. None survived the vote. The vote named the missing field correctly on 64/64 omissions, up from 63/64 (457 entries, 1.42% unknown to 494 entries, 1.35%). It explicitly identified 55/64 unsupported requests and 50/64 conflicts (494 entries, 1.21% and 1.37% unknown).
- **Retrieval.** The strongest retrieval control applied direction and fit rules. It recovered 82/192 complete graphs, 25.52 points more than the Gen-69 vote [14.58, 36.98]. It also returned 30 incorrect complete designs and drafted on 45 negatives. The label parser returned seven correct designs and no wrong ones. The controls share the Gen-69 input stream (494 entries, 1.33% unknown on complete requests and 1.31% on negatives). They have no learned vocabulary.

### Did the new predictions help?

For the same Gen-69 shaft predictions, using the component score increased exact raw graphs from 258 to 262 out of 288 and reduced incorrect drafts from ten to two (494 entries, 0.95% unknown). Among 144 paired attempts where the two wall labels exchanged places, both full graphs were correct in 131 pairs, up from 129. Looking only at the two walls, both were assigned correctly in 131 pairs, down from 133. The component score alone cannot explain the improvement over Gen-68. Suppressing the new request-class output kept the fresh raw totals at 547/576 correct complete graphs and 33/576 wrong negative drafts (494 entries, 1.33% and 1.31% unknown).

### Exploratory replay after scoring

The reviewer interpreted a labelled length of a bushing inside its housing as the span of the housing itself. A separate [diagnostic](scripts/check_shaft_labels.py) marks this phrase as insertion only when a distinct clause gives the housing length. It preserves all numbers and their positions and reuses the saved predictions and locked voting rule. It changes no benchmark evidence or deployed command.

The diagnostic changed 40 complete shaft reviews and recovered **eight** additional correct drafts (12 to 20 of 96, 494 entries, 0.95% unknown). Across the full fresh panel it relabelled 78/384 requests, returned 41 correct drafts and no wrong ones (494 entries, 1.32% unknown). It changed none of the 3,288 earlier requests (494 entries, 2.34% unknown). This test was designed after observing the failures. The official result remains 33/192.

**Next study.** Freeze a component-aware review rule before testing new phrasing. Pair ambiguous lengths with explicit insertions, test unsupported features that use familiar words, and measure false refusals on planters and earlier shaft language. Keep the three-model check and the independent drawing inspection. Evaluate with separate writers before considering deployment. The local writer study had zero completed forms. No physical parts were tested.

## What changed

The same 15 legal programs cover mounting plates, ring and seat pairs, cylindrical planters and four- or five-part shaft assemblies. A request still needs explicit measurements. The network predicts operations and associates number positions with dimension fields. It sees a placeholder for each number. Decimal arithmetic copies the supplied magnitude, applies the unit, direction and clearance convention, and the compiler calculates dependent dimensions.

**Component prediction.** In addition to its field prediction, the encoder predicts which part or feature owns each quantity. The bushing and the housing both have walls. Likewise a planter side and its floor each have a thickness. For shafts the decoder also compares bushing insertion, shaft length and housing length. Within each competing group, it adds half the owner logit to the logarithm of the field probability, then normalizes to the original probability mass of the group. The chosen family comes from predicted operations. The inference code never receives the expected drawing.

**Clarification.** An extra query classifies complete requests, omissions, unsupported features and conflicts. Confident unsupported and conflict predictions take priority over naming a missing dimension. A draft also needs at least 0.5 probability for the complete class, must pass the original ask and missing-field checks and must produce a consistent graph. A separate reviewer looks for distinct labelled sources for both thicknesses even when they are equal. It can veto a draft. It cannot change a dimension or combine partial predictions.

**Training.** Three independent four-block encoders use width 192, six attention heads, two local convolutions, BF16 and eight epochs each. The two new cross-entropy terms have weights 0.6 for number ownership and 0.5 for request class. Only complete examples supervise owners. The 37,800 earlier negatives without a known cause still train the binary ask decision. The operation, number-role, inverse-role, missing-field, direction and clearance objectives carry over. Eligible word masking stays at 4.5%.

The release contains 340,000 unique synthetic requests. It retains all 260,000 Gen-68 rows and adds 50,000 complete requests plus 10,000 of each new negative type. Among the additions, 15,000 pairs exchange the shaft assembly wall labels and 5,000 pairs exchange planter wall and floor labels. These pairs keep the numbers and units in the same order. The other 10,000 complete additions cover rings and plates. Across generations, 252,200 complete requests describe 222,200 distinct targets. The remaining 87,800 require clarification. The release includes 44,400 complete shaft requests with a spacer and 44,400 without one.

Initial preparation stopped on the 128-token training limit. Seven requests exceeded that limit. The corrected preparation used the existing 192-token inference limit and padded to the actual maximum of 132 tokens. No request was truncated or dropped. Each complete drawing passed analytical validation and labelled reconstruction. Building 222,200 distinct training solids in OCCT was outside this study.

## Protocol and limits

The 3,288 earlier requests were exposed development data. The separate challenge writer had access to the CAD schema and geometry constraints, without access to the models, training templates or earlier evaluations. This is a synthetic challenge. It contains 96 complete shaft, 48 planter, 24 plate and 24 ring requests in six styles. Each has a matched negative. There are 64 omissions, 64 unsupported features and 64 contradictions. Every field appears as an omission. The complete challenge covers all 15 programs. No training text or complete target matched any evaluation row, including a comparison with plate axes sorted. The same operations, terms and design families recur throughout.

The Gen-68 comparison uses its original calibrated policy. Gen-69 requires three identical whole graphs from three seeds after review. Calibration considers only development thresholds 0.8, 0.9, 0.95, 0.99 and 0.999. The setting with the most correct drafts and zero incorrect drafts wins, with ties going to the stricter threshold. If no threshold qualifies, all drafts are withheld. The policy and checkpoint hashes are written before the first Gen-69 prediction on the new challenge.

The primary comparison is the change in exact voted drafts per complete request. Each paired interval uses 2,000 bootstrap draws within family, holding the three training seeds fixed. A swap pair stays together in every draw. Thus 192 complete descriptions give 120 sampled groups. The intervals measure variation among synthetic requests. They cannot establish transfer across writers or account for retraining uncertainty.

Promotion requires positive voted gains on both earlier shaft sets and the new shaft set, no increase in raw wrong drafts on fresh negatives, at least 90% raw exact for each seed in each fresh family, no wrong voted drafts on either fresh half and a positive lower bound for the primary improvement. Reusing an earlier panel makes it useful for regression checks only.

Six deterministic controls use the same release. The last two retrieval variants build on the same nearest example and numeric alignment. One applies direction rules. The other also applies fit conventions. Neither uses the neural checker. Two more comparisons suppress one learned output at decoding time while retaining the same weights and forward pass. These comparisons cannot separate the effects of adding training data and changing the loss.

## Shaft verification

**With supplied measurements.** The shaft compiler now re-evaluates the existing link equations using decimal representations of input dimensions before testing eligibility. Floating-point cancellation previously admitted a clearance exactly at the strict minimum and could reject flange support or projection exactly at the inclusive minimum. Regression tests cover both sides of those boundaries. Serialized link values and OCCT geometry remain floating point.

**STEP round-trip.** The dedicated wall-swap test covers each of the 48 shaft pairs in both directions. All 96 original assemblies and all 96 linked wall edits passed inspection and reopened. Each edit reproduced its opposite drawing. The housing outside diameter remained equal in all 96 cases. Checking each original STEP against the opposite drawing rejected all 96 stale assemblies and identified all changed components. The shaft, topology, clearance and worst-case fit checks still passed on the stale assemblies. There were no timeouts or worker errors. These checks reuse the shaft challenge drawings and do not provide additional independent language samples.

## Reproducibility and safeguards

A separate recount checked 95,472 decisions over 3,672 requests, including all refusals. The Gen-68 replay matched every prior graph, reason and decision on all 3,288 exposed requests. The prior vote matched on all 3,288 as well. Confidence varied in 40 of 9,864 raw records, 24 individually reviewed records and six votes. The largest absolute difference was 0.000000239. None crossed a review threshold. The 457-entry vocabulary and unknown-token counts matched the retained records.

**With supplied measurements.** The compiler built all 192 supplied drawings and all 192 linked revisions, including those withheld by every text method. Each revision added 2 mm to the main diameter or plate length.

**STEP round-trip.** All 192 original assemblies and all 192 revisions reopened and passed the independent drawing checks. There was a preliminary drawing run before correcting the decimal boundary checks. The final protocol repeated this test after the fix.

The separate [scan regression](GEN65.md) reproduced the retained 5,940-attempt Gen-64 recount and 30-case CPU replay byte for byte. All 30 raw T1 drafts agreed on discrete structure across backends. Linear values differed by at most 0.01 mm for 29/30, with a maximum backend difference of 0.286 mm. This measures raw prediction reproducibility. No new scan fitting or training occurred.

[Implementation checks](https://github.com/andrea-mucci/FormaCAD/actions/runs/49671691442) passed Ruff and 2,126 CPU tests. Ten local review commands reached 57 package modules and zero evaluation imports. The [writing study](WRITER_EVALUATION.md) supports a paired comparison between both calibrated generations. The four-form reporting minimum remains in effect.

## Compute and privacy

One temporary on-demand RunPod RTX 4090 trained seeds 6900, 6901 and 6902 in 365.59, 356.95 and 359.41 seconds. Total training time from unrounded measurements was 1,081.94 GPU seconds. Each model made 10,632 updates on 2,720,000 presentations at batch size 256, with a peak of 2,798 MiB reserved. Each encoder has 2,333,441 trainable parameters. The three separate checkpoints contain 7,000,323 parameters in total. No training or timing pilots ran locally.

The Gen-69 budget was $12 including storage and idle time, with an $11 shutdown threshold. Displayed credit decreased by **$0.30**. The pre-deployment to shutdown-request window was 1,278 seconds. At the quote of $0.89 per GPU hour plus $0.012 per hour for the 85 GB ephemeral disk, that window costs approximately $0.32. The conservative estimate including time to verify removal was $0.35 rounded up. An itemized invoice was unavailable. The dashboard showed zero GPUs, vCPUs, endpoints and stored GB. The billing page confirmed **$0.000/hour**. This authorization ended with Gen-69.

The worker received 17 allowlisted source and dependency files plus temporary setup code. It regenerated the synthetic training release from source. All earlier weights, evaluation panels, human responses, real meshes and private manifests stayed local. Before requesting shutdown, local checks reproduced the release byte for byte, verified seven SHA-256 digests and checked each checkpoint using restricted loading, including tensor structure, finite values, seeds, training fingerprints and schedules. A local inference sanity check passed. The one-use public key override was removed and the local ephemeral key agent stopped.

Local evaluation and verification used thermal pauses with the system profile unchanged. Across 2,426 one-second samples the CPU package median was 94 °C, the 95th percentile was 98 °C and the peak was 100 °C. There were 68 samples at 100 °C. This remains an operational limitation.

## Results by method

Each cell gives **correct / attempted (wrong drafts)**. A complete prompt requires the entire graph, including feature choices and supplied values. Withholding fails on a complete prompt and succeeds on a negative. The first row shows unknown-token rates for 457 Gen-68 entries and 494 Gen-69 entries. Controls use Gen-69 tokens without a learned vocabulary. Raw and individual review pool three attempts per request. Each vote makes one decision per request.

### Fresh synthetic requests

| Method | Plate | Ring | Planter | Shaft | Complete | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 457 / 494 | 1.06% / 1.06% | 1.27% / 1.27% | 2.68% / 2.43% | 0.95% / 0.95% | 1.39% / 1.33% | 1.61% / 1.31% |
| Fixed graph | 0/24 (24) | 0/24 (24) | 0/48 (48) | 0/96 (96) | 0/192 (192) | 0/192 (192) |
| Nearest graph | 0/24 (22) | 0/24 (21) | 0/48 (44) | 0/96 (70) | 0/192 (157) | 32/192 (160) |
| Aligned | 18/24 (2) | 9/24 (12) | 18/48 (8) | 12/96 (50) | 57/192 (72) | 141/192 (51) |
| Aligned + direction | 18/24 (2) | 9/24 (12) | 18/48 (8) | 12/96 (50) | 57/192 (72) | 141/192 (51) |
| Aligned + direction + fit | 18/24 (2) | 18/24 (2) | 20/48 (2) | 26/96 (24) | 82/192 (30) | 147/192 (45) |
| Label parser | 7/24 (0) | 0/24 (0) | 0/48 (0) | 0/96 (0) | 7/192 (0) | 192/192 (0) |
| Gen-68 raw | 72/72 (0) | 72/72 (0) | 128/144 (2) | 204/288 (12) | 476/576 (14) | 524/576 (52) |
| Gen-68 review | 51/72 (0) | 30/72 (0) | 38/144 (0) | 38/288 (0) | 157/576 (0) | 576/576 (0) |
| Gen-68 vote | 17/24 (0) | 10/24 (0) | 16/48 (0) | 10/96 (0) | 53/192 (0) | 192/192 (0) |
| Gen-69 without owner | 71/72 (0) | 72/72 (0) | 142/144 (0) | 258/288 (10) | 543/576 (10) | 543/576 (33) |
| Gen-69 without issue | 71/72 (0) | 72/72 (0) | 142/144 (0) | 262/288 (2) | 547/576 (2) | 543/576 (33) |
| Gen-69 raw | 71/72 (0) | 72/72 (0) | 142/144 (0) | 262/288 (2) | 547/576 (2) | 543/576 (33) |
| Gen-69 review | 51/72 (0) | 30/72 (0) | 44/144 (0) | 46/288 (0) | 171/576 (0) | 571/576 (5) |
| Gen-69 vote | 12/24 (0) | 9/24 (0) | 0/48 (0) | 12/96 (0) | 33/192 (0) | 192/192 (0) |

### Reasons to withhold on the fresh set

| Method | Omission | Conflict | Unsupported |
| --- | ---: | ---: | ---: |
| Unknown 457 / 494 | 1.42% / 1.35% | 1.43% / 1.37% | 1.95% / 1.21% |
| Fixed graph | 0/64 (64) | 0/64 (64) | 0/64 (64) |
| Nearest graph | 7/64 (57) | 15/64 (49) | 10/64 (54) |
| Aligned | 62/64 (2) | 63/64 (1) | 16/64 (48) |
| Aligned + direction | 62/64 (2) | 63/64 (1) | 16/64 (48) |
| Aligned + direction + fit | 62/64 (2) | 64/64 (0) | 21/64 (43) |
| Label parser | 64/64 (0) | 64/64 (0) | 64/64 (0) |
| Gen-68 raw | 192/192 (0) | 192/192 (0) | 140/192 (52) |
| Gen-68 review | 192/192 (0) | 192/192 (0) | 192/192 (0) |
| Gen-68 vote | 64/64 (0) | 64/64 (0) | 64/64 (0) |
| Gen-69 without owner | 192/192 (0) | 192/192 (0) | 159/192 (33) |
| Gen-69 without issue | 192/192 (0) | 192/192 (0) | 159/192 (33) |
| Gen-69 raw | 192/192 (0) | 192/192 (0) | 159/192 (33) |
| Gen-69 review | 192/192 (0) | 192/192 (0) | 187/192 (5) |
| Gen-69 vote | 64/64 (0) | 64/64 (0) | 64/64 (0) |

### Previously exposed descriptions

| Method | Earlier shafts 67 | Earlier shafts 68 | All 67 | All 68 | All dev complete | All dev negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 457 / 494 | 1.17% / 1.17% | 0.36% / 0.18% | 3.03% / 2.94% | 0.84% / 0.48% | 2.89% / 2.61% | 2.03% / 1.70% |
| Fixed graph | 0/48 (48) | 0/48 (48) | 0/384 (384) | 0/384 (384) | 0/2274 (2274) | 0/1014 (1014) |
| Nearest graph | 0/48 (48) | 0/48 (47) | 36/384 (321) | 38/384 (317) | 0/2274 (1969) | 172/1014 (842) |
| Aligned | 11/48 (25) | 9/48 (25) | 175/384 (127) | 232/384 (90) | 911/2274 (475) | 783/1014 (231) |
| Aligned + direction | 11/48 (25) | 9/48 (25) | 178/384 (124) | 235/384 (87) | 915/2274 (471) | 785/1014 (229) |
| Aligned + direction + fit | 11/48 (19) | 19/48 (14) | 196/384 (83) | 254/384 (52) | 901/2274 (276) | 816/1014 (198) |
| Label parser | 0/48 (0) | 0/48 (0) | 204/384 (7) | 204/384 (4) | 998/2274 (4) | 903/1014 (111) |
| Gen-68 raw | 0/144 (0) | 77/144 (5) | 719/1152 (91) | 1002/1152 (58) | 5422/6822 (61) | 2817/3042 (225) |
| Gen-68 review | 0/144 (0) | 27/144 (0) | 654/1152 (0) | 834/1152 (0) | 3949/6822 (0) | 3042/3042 (0) |
| Gen-68 vote | 0/48 (0) | 4/48 (0) | 210/384 (0) | 268/384 (0) | 1277/2274 (0) | 1014/1014 (0) |
| Gen-69 without owner | 0/144 (0) | 107/144 (7) | 754/1152 (75) | 1064/1152 (28) | 5725/6822 (117) | 2913/3042 (129) |
| Gen-69 without issue | 0/144 (0) | 109/144 (7) | 754/1152 (75) | 1071/1152 (29) | 5737/6822 (118) | 2913/3042 (129) |
| Gen-69 raw | 0/144 (0) | 107/144 (7) | 754/1152 (75) | 1068/1152 (29) | 5729/6822 (118) | 2914/3042 (128) |
| Gen-69 review | 0/144 (0) | 71/144 (0) | 669/1152 (0) | 875/1152 (0) | 4134/6822 (0) | 3039/3042 (3) |
| Gen-69 vote | 0/48 (0) | 19/48 (0) | 215/384 (0) | 264/384 (0) | 1025/2274 (0) | 1014/1014 (0) |

### Replication and paired changes

Counts give exact outcomes by seed. Changes are percentage points with paired 95% intervals. Individual review uses 0.95. Both generations use three predictions per vote. Positive values on negatives mean more refusals.

| Set | Unknown 457 / 494 | Requests | Gen-68 raw | Gen-69 raw | Raw change | Individual review change | Voted change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 1.06% / 1.06% | 24 | 24, 24, 24 | 23, 24, 24 | -1.39 [-4.17, +0.00] | +0.00 [+0.00, +0.00] | -20.83 [-37.50, -4.17] |
| Ring | 1.27% / 1.27% | 24 | 24, 24, 24 | 24, 24, 24 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -4.17 [-12.50, +0.00] |
| Planter | 2.68% / 2.43% | 48 | 42, 42, 44 | 46, 48, 48 | +9.72 [-1.39, +23.61] | +4.17 [-1.39, +11.11] | -33.33 [-54.17, -16.67] |
| Shaft | 0.95% / 0.95% | 96 | 70, 64, 70 | 92, 86, 84 | +20.14 [+11.81, +29.17] | +2.78 [+0.69, +5.56] | +2.08 [+0.00, +6.25] |
| Complete | 1.39% / 1.33% | 192 | 160, 154, 162 | 185, 182, 180 | +12.33 [+7.12, +17.71] | +2.43 [+0.35, +4.86] | -10.42 [-16.15, -4.69] |
| Negative | 1.61% / 1.31% | 192 | 178, 178, 168 | 181, 181, 181 | +3.30 [+1.22, +5.56] | -0.87 [-2.26, +0.00] | +0.00 [+0.00, +0.00] |

### Swapped measurements and paired requests

Each wall column requires both competing thicknesses on both drawings with the correct operations. Each graph column requires both entire graphs. The final column requires the correct complete graph and a refusal of its matched negative from the same seed or decision policy.

| Method | Shaft walls | Shaft graphs | Planter side and floor | Planter graphs | Complete and refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unknown 457 / 494 | 0.95% / 0.95% | 0.95% / 0.95% | 2.68% / 2.43% | 2.68% / 2.43% | 1.39% / 1.33% complete, 1.61% / 1.31% negative |
| Fixed graph | 0/48 | 0/48 | 0/24 | 0/24 | 0/192 |
| Nearest graph | 0/48 | 0/48 | 0/24 | 0/24 | 0/192 |
| Aligned | 14/48 | 6/48 | 11/24 | 9/24 | 35/192 |
| Aligned + direction | 14/48 | 6/48 | 11/24 | 9/24 | 35/192 |
| Aligned + direction + fit | 14/48 | 13/48 | 11/24 | 10/24 | 51/192 |
| Label parser | 0/48 | 0/48 | 0/24 | 0/24 | 7/192 |
| Gen-68 raw | 106/144 | 102/144 | 64/72 | 64/72 | 430/576 |
| Gen-68 review | 19/144 | 19/144 | 19/72 | 19/72 | 157/576 |
| Gen-68 vote | 5/48 | 5/48 | 8/24 | 8/24 | 53/192 |
| Gen-69 without owner | 133/144 | 129/144 | 71/72 | 71/72 | 510/576 |
| Gen-69 without issue | 131/144 | 131/144 | 71/72 | 71/72 | 514/576 |
| Gen-69 raw | 131/144 | 131/144 | 71/72 | 71/72 | 514/576 |
| Gen-69 review | 23/144 | 23/144 | 22/72 | 22/72 | 166/576 |
| Gen-69 vote | 6/48 | 6/48 | 0/24 | 0/24 | 33/192 |

### Asking for the right field

A generic refusal earns no field credit. Naming a wrong field counts separately.

| Method | Correct field | Wrong field |
| --- | ---: | ---: |
| Unknown 457 / 494 | 1.42% / 1.35% | 1.42% / 1.35% |
| Fixed graph | 0/64 | 0/64 |
| Nearest graph | 0/64 | 0/64 |
| Aligned | 0/64 | 0/64 |
| Aligned + direction | 0/64 | 0/64 |
| Aligned + direction + fit | 0/64 | 0/64 |
| Label parser | 0/64 | 0/64 |
| Gen-68 raw | 179/192 | 5/192 |
| Gen-68 review | 179/192 | 5/192 |
| Gen-68 vote | 63/64 | 1/64 |
| Gen-69 without owner | 191/192 | 0/192 |
| Gen-69 without issue | 191/192 | 0/192 |
| Gen-69 raw | 191/192 | 0/192 |
| Gen-69 review | 191/192 | 0/192 |
| Gen-69 vote | 64/64 | 0/64 |

### Review risk and coverage

Each row combines complete and must-ask cases. Correct drafts exclude correct refusals. Conditional error is incorrect drafts divided by returned drafts. A dash means no returns. Only development results at three votes selected the operating point. Two votes and fresh alternatives are diagnostic.

**Development** · vocabulary 494 · 2.34% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1416 | 0 | 1 | 1417/3288 | 43.10% | 0.07% |
| 2 | 0.9 | 1404 | 0 | 1 | 1405/3288 | 42.73% | 0.07% |
| 2 | 0.95 | 1393 | 0 | 1 | 1394/3288 | 42.40% | 0.07% |
| 2 | 0.99 | 1362 | 0 | 1 | 1363/3288 | 41.45% | 0.07% |
| 2 | 0.999 | 1241 | 0 | 1 | 1242/3288 | 37.77% | 0.08% |
| 3 | 0.8 | 1349 | 0 | 1 | 1350/3288 | 41.06% | 0.07% |
| 3 | 0.9 | 1332 | 0 | 1 | 1333/3288 | 40.54% | 0.08% |
| 3 | 0.95 | 1309 | 0 | 1 | 1310/3288 | 39.84% | 0.08% |
| 3 | 0.99 | 1224 | 0 | 1 | 1225/3288 | 37.26% | 0.08% |
| 3 | 0.999 | 1025 | 0 | 0 | 1025/3288 | 31.17% | 0.00% |

**Fresh** · vocabulary 494 · 1.32% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 63 | 0 | 2 | 65/384 | 16.93% | 3.08% |
| 2 | 0.9 | 61 | 0 | 2 | 63/384 | 16.41% | 3.17% |
| 2 | 0.95 | 57 | 0 | 2 | 59/384 | 15.36% | 3.39% |
| 2 | 0.99 | 51 | 0 | 1 | 52/384 | 13.54% | 1.92% |
| 2 | 0.999 | 45 | 0 | 1 | 46/384 | 11.98% | 2.17% |
| 3 | 0.8 | 57 | 0 | 2 | 59/384 | 15.36% | 3.39% |
| 3 | 0.9 | 53 | 0 | 2 | 55/384 | 14.32% | 3.64% |
| 3 | 0.95 | 51 | 0 | 1 | 52/384 | 13.54% | 1.92% |
| 3 | 0.99 | 46 | 0 | 1 | 47/384 | 12.24% | 2.13% |
| 3 | 0.999 | 33 | 0 | 0 | 33/384 | 8.59% | 0.00% |

### Role assignment with supplied measurements

The first ratio counts exact values against every required value on the 192 fresh complete requests. Bound counts require a matching operation list. Mean absolute error is conditional on binding. Lengths use millimetres, angles use degrees and counts are unitless. Withholding difficult fields can reduce the conditional mean. The graph convention for clearance is diametral for shafts and rings and radial for saucers. Both generation rows without a voting label represent raw attempts.

#### Raw predictions and original controls

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 494 at 1.33% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| b · Nearest graph | 494 at 1.33% | 3/60, 37, 11.18 | 2/144, 77, 0.3092 | 0/12, 10, 3.94 |
| c · Aligned retrieval | 494 at 1.33% | 31/60, 35, 2.85 | 30/144, 71, 2.318 | 9/12, 10, 2.4 |
| d · Rule parser | 494 at 1.33% | 0/60, 0, — | 0/144, 0, — | 3/12, 3, 0 |
| e · Gen-68 | 457 at 1.39% | 170/180, 170, 0 | 360/432, 360, 0 | 36/36, 36, 0 |
| f · Gen-69 | 494 at 1.33% | 178/180, 178, 0 | 408/432, 408, 0 | 35/36, 35, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 494 at 1.33% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 494 at 1.33% | 0/180, 103, 12.42 | 0/24, 6, 2.667 | 2/96, 44, 1.205 |
| c · Aligned retrieval | 494 at 1.33% | 84/180, 95, 2.162 | 4/24, 4, 0 | 28/96, 38, 1.069 |
| d · Rule parser | 494 at 1.33% | 3/180, 3, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-68 | 457 at 1.39% | 454/540, 454, 0 | 62/72, 62, 0 | 216/288, 216, 0 |
| f · Gen-69 | 494 at 1.33% | 513/540, 513, 0 | 70/72, 70, 0 | 264/288, 264, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 494 at 1.33% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| b · Nearest graph | 494 at 1.33% | 0/48, 28, 2.007 | 0/168, 93, 10.78 | 0/12, 10, 3.44 |
| c · Aligned retrieval | 494 at 1.33% | 26/48, 26, 0 | 70/168, 85, 6.435 | 9/12, 10, 0.8 |
| d · Rule parser | 494 at 1.33% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| e · Gen-68 | 457 at 1.39% | 128/144, 130, 0.02 | 418/504, 418, 0 | 36/36, 36, 0 |
| f · Gen-69 | 494 at 1.33% | 142/144, 142, 0 | 478/504, 478, 0 | 36/36, 36, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 494 at 1.33% | 0/120, 6, 48.57 | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 494 at 1.33% | 0/120, 64, 22.49 | 6/24, 12, 0.8333 | 0/96, 44, 2.555 |
| c · Aligned retrieval | 494 at 1.33% | 52/120, 58, 11.53 | 10/24, 10, 0 | 34/96, 38, 4.189 |
| d · Rule parser | 494 at 1.33% | 7/120, 7, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-68 | 457 at 1.39% | 280/360, 288, 1.083 | 62/72, 62, 0 | 212/288, 216, 1.241 |
| f · Gen-69 | 494 at 1.33% | 335/360, 335, 0 | 72/72, 72, 0 | 262/288, 264, 0.536 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 494 at 1.33% | 0/96, 0, — | 0/24, 6, 9.7 | 0/120, 0, — |
| b · Nearest graph | 494 at 1.33% | 0/96, 44, 13.24 | 0/24, 20, 5.6 | 15/120, 65, 0.02923 |
| c · Aligned retrieval | 494 at 1.33% | 28/96, 38, 15.21 | 18/24, 20, 10.8 | 53/120, 59, 0.7342 |
| d · Rule parser | 494 at 1.33% | 0/96, 0, — | 7/24, 7, 0 | 0/120, 0, — |
| e · Gen-68 | 457 at 1.39% | 204/288, 216, 2.685 | 72/72, 72, 0 | 288/360, 288, 0 |
| f · Gen-69 | 494 at 1.33% | 262/288, 264, 0.536 | 71/72, 71, 0 | 336/360, 336, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 494 at 1.33% | 0/24, 0, — | 0/168, 0, — | 0/24, 6, 40.9 |
| b · Nearest graph | 494 at 1.33% | 0/24, 12, 48.83 | 0/168, 93, 1.455 | 0/24, 20, 15.96 |
| c · Aligned retrieval | 494 at 1.33% | 6/24, 10, 57.2 | 71/168, 85, 5.719 | 19/24, 20, 1.66 |
| d · Rule parser | 494 at 1.33% | 0/24, 0, — | 0/168, 0, — | 7/24, 7, 0 |
| e · Gen-68 | 457 at 1.39% | 62/72, 62, 0 | 416/504, 418, 0.00622 | 72/72, 72, 0 |
| f · Gen-69 | 494 at 1.33% | 72/72, 72, 0 | 478/504, 478, 0 | 71/72, 71, 0 |

#### Voted drafts and controls for fit and direction

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 494 at 1.33% | 31/60, 35, 2.85 | 30/144, 71, 2.318 | 9/12, 10, 2.4 |
| b · Direction retrieval | 494 at 1.33% | 31/60, 35, 2.85 | 30/144, 71, 2.318 | 9/12, 10, 2.4 |
| c · Fit + direction retrieval | 494 at 1.33% | 31/60, 34, 2.058 | 58/144, 58, 0 | 9/12, 10, 2.4 |
| d · Rule parser | 494 at 1.33% | 0/60, 0, — | 0/144, 0, — | 3/12, 3, 0 |
| e · Gen-68 vote | 457 at 1.39% | 20/60, 20, 0 | 32/144, 32, 0 | 8/12, 8, 0 |
| f · Gen-69 vote | 494 at 1.33% | 11/60, 11, 0 | 21/144, 21, 0 | 5/12, 5, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 494 at 1.33% | 84/180, 95, 2.162 | 4/24, 4, 0 | 28/96, 38, 1.069 |
| b · Direction retrieval | 494 at 1.33% | 84/180, 95, 2.162 | 4/24, 4, 0 | 28/96, 38, 1.069 |
| c · Fit + direction retrieval | 494 at 1.33% | 79/180, 82, 0.4487 | 4/24, 4, 0 | 28/96, 30, 0.1233 |
| d · Rule parser | 494 at 1.33% | 3/180, 3, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-68 vote | 457 at 1.39% | 44/180, 44, 0 | 4/24, 4, 0 | 10/96, 10, 0 |
| f · Gen-69 vote | 494 at 1.33% | 26/180, 26, 0 | 0/24, 0, — | 12/96, 12, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 494 at 1.33% | 26/48, 26, 0 | 70/168, 85, 6.435 | 9/12, 10, 0.8 |
| b · Direction retrieval | 494 at 1.33% | 26/48, 26, 0 | 70/168, 85, 6.435 | 9/12, 10, 0.8 |
| c · Fit + direction retrieval | 494 at 1.33% | 22/48, 22, 0 | 65/168, 72, 3.469 | 9/12, 10, 0.8 |
| d · Rule parser | 494 at 1.33% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| e · Gen-68 vote | 457 at 1.39% | 16/48, 16, 0 | 36/168, 36, 0 | 6/12, 6, 0 |
| f · Gen-69 vote | 494 at 1.33% | 0/48, 0, — | 21/168, 21, 0 | 2/12, 2, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 494 at 1.33% | 52/120, 58, 11.53 | 10/24, 10, 0 | 34/96, 38, 4.189 |
| b · Direction retrieval | 494 at 1.33% | 52/120, 58, 11.53 | 10/24, 10, 0 | 34/96, 38, 4.189 |
| c · Fit + direction retrieval | 494 at 1.33% | 48/120, 50, 5.085 | 6/24, 6, 0 | 30/96, 30, 0 |
| d · Rule parser | 494 at 1.33% | 7/120, 7, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-68 vote | 457 at 1.39% | 27/120, 27, 0 | 8/24, 8, 0 | 10/96, 10, 0 |
| f · Gen-69 vote | 494 at 1.33% | 24/120, 24, 0 | 0/24, 0, — | 12/96, 12, 0 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 494 at 1.33% | 28/96, 38, 15.21 | 18/24, 20, 10.8 | 53/120, 59, 0.7342 |
| b · Direction retrieval | 494 at 1.33% | 28/96, 38, 15.21 | 18/24, 20, 10.8 | 53/120, 59, 0.7342 |
| c · Fit + direction retrieval | 494 at 1.33% | 26/96, 30, 6.8 | 18/24, 20, 10.8 | 48/120, 50, 0.8392 |
| d · Rule parser | 494 at 1.33% | 0/96, 0, — | 7/24, 7, 0 | 0/120, 0, — |
| e · Gen-68 vote | 457 at 1.39% | 10/96, 10, 0 | 17/24, 17, 0 | 20/120, 20, 0 |
| f · Gen-69 vote | 494 at 1.33% | 12/96, 12, 0 | 12/24, 12, 0 | 21/120, 21, 0 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 494 at 1.33% | 6/24, 10, 57.2 | 71/168, 85, 5.719 | 19/24, 20, 1.66 |
| b · Direction retrieval | 494 at 1.33% | 10/24, 10, 0 | 71/168, 85, 5.719 | 19/24, 20, 1.66 |
| c · Fit + direction retrieval | 494 at 1.33% | 6/24, 6, 0 | 70/168, 72, 0.05139 | 19/24, 20, 1.66 |
| d · Rule parser | 494 at 1.33% | 0/24, 0, — | 0/168, 0, — | 7/24, 7, 0 |
| e · Gen-68 vote | 457 at 1.39% | 8/24, 8, 0 | 36/168, 36, 0 | 17/24, 17, 0 |
| f · Gen-69 vote | 494 at 1.33% | 0/24, 0, — | 21/168, 21, 0 | 12/24, 12, 0 |

## Reproduction

Use a new private directory outside Git for `ROOT`, a verified Gen-68 directory for `OLD` and a private Gen-69 model directory for `MODELS`. Run the local commands in the pinned CPU environment.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --relations "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark --relations "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
python -m scripts.check_shaft_swaps
```

Only on an authorized temporary RunPod GPU, use the GPU lock file and a new output directory outside the worker source tree. The worker needs the training code and dependencies. It generates all synthetic examples from source.

```bash
python -m scripts.train_assemblies --relations "$WORK/output" --temporary --train
```

Copy `release.json` and the three pairs of checkpoint and JSON files into `MODELS`. Verify the seven worker hashes locally, compare releases, verify weights, terminate the worker and confirm zero resources. Different environments may produce different weights.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --relations "$MODELS" --verify
```

Score locally. The protocol is write-once. Use `--verify` in place of `--score` for a strict replay on existing artifacts. The separate recount needs the model directories and recorded evidence. The optional label diagnostic runs only after scoring.

```bash
python -m scripts.dialogue_benchmark --relations "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue --relations "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_dialogue --relations "$OLD" "$MODELS" "$ROOT/benchmark" --dimensions
python -m scripts.check_shaft_labels "$OLD" "$MODELS" "$ROOT/benchmark"
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
```

Use the [local design command](TEXT_DESIGN.md) and [offline writing study](WRITER_EVALUATION.md) with trusted local directories. Keep artifacts and responses outside version control.
