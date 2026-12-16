# FormaCAD Gen-70 | Can the model tell which part a dimension belongs to?

**Keep Gen-67 as a research reference and inspect every draft.** Gen-70 failed its promotion criteria. It improved the number of correct drafts on a fresh synthetic challenge, but the improvement came entirely from mounting plates. No new shaft assembly reached review. The volunteer study has zero completed forms. Generalization to human requests remains unmeasured.

## What reached review

The primary result increased from **7 to 12 exact drafts out of 192** complete requests (494 vocabulary entries at 3.85% unknown tokens, 517 at 3.59%). That is 3.65% to 6.25%, a paired gain of 2.60 percentage points with a 95% interval of +1.04 to +4.69. Gen-70 withheld 180 valid requests. The two votes withheld all 192 matched requests needing clarification (494 at 4.22%, 517 at 3.87%). No incorrect draft reached the final vote output. Twelve returns offer little evidence about the error rate of future drafts.

The Gen-70 vote required agreement by all three models at a confidence threshold of 0.8, selected on development. Raising it back to 0.999 after scoring would have reduced the total from 12 to 11 across 384 fresh requests (517 at 3.73%). The threshold explains little of the shortfall. On the complete requests alone, changing just the reviewer increased the Gen-69 total from 7 to 9 (494 at 3.85%) and the Gen-70 total from 9 to 12 (517 at 3.59%). The aligned retrieval control with direction and fit conversion produced 23 exact drafts and 72 incorrect ones on those same 192 requests. It also proposed 53 incorrect drafts on the negatives.

**Raw network.** Exact graphs increased from 125/576 to 139/576 across three seeds (494 at 3.85%, 517 at 3.59%). The paired change of +2.43 points had an interval of −0.17 to +5.03. Incorrect drafts increased from two to nine. The networks missed the minimum per-family accuracy criterion. Removing either the owner or issue scores at inference left the fresh exact totals unchanged.

**With supplied measurements.** Of 4,320 required field assignments across the three seeds, 673 were exact in Gen-69 and 822 in Gen-70 (494 at 3.85%, 517 at 3.59%). Gen-70 bound 836 values on matching operation lists. Fourteen were incorrect. Its final vote covered just 50 of 1,440 required values, all exact (517 at 3.59%). Conditional error among returned fields hides how many values were never returned.

## Where the system fails

**Shaft descriptions.** On the exposed Gen-69 shafts, the new vote returned 88/96 exact drafts, up from 12/96 (494 and 517 entries, both 0.95% unknown). Holding Gen-69 predictions and threshold fixed, the new reviewer alone raised that count to 66. The oldest exposed shaft panel stayed at 0/48 (494 at 1.17%, 517 at 0.94%). Both votes returned 0/96 on the new shaft challenge (494 at 4.01%, 517 at 3.71%). Neither generation distinguished the 12 clear insertions from their ambiguous counterparts at the final decision level (494 at 3.67% and 2.85%, 517 at 3.29% and 2.65%, respectively).

**Raw network.** Gen-70 reported a conflict on 244 of 288 complete shaft attempts and produced only five exact and two wrong drafts (517 at 3.71%). Two of 144 attempts on paired wall exchanges got both graphs right. Rejecting fewer low-confidence drafts alone cannot recover a graph the model never proposed.

**Clarifications.** On the 64 omissions the voted internal reason named the correct field in 25 cases, up from 19, and named the wrong one in seven, up from one (494 at 3.40%, 517 at 3.19%). This counts only explicit `missing-*` reasons. Other checks and the wording shown by the command are outside that metric.

**Raw network.** On unsupported changes, incorrect drafts dropped from 19 to seven of 192 attempts (494 at 4.37%, 517 at 3.92%). On conflicts they rose from five to 15 of 192 (494 at 4.72%, 517 at 4.35%). A post-study split compared the parsed number sequence of each conflict with its complete twin. All errors were among the 32 conflicts preserving that sequence, five versus 15 in 96 attempts (494 at 4.34%, 517 at 3.98%). Neither generation made an error on the other 96 attempts (494 at 5.13%, 517 at 4.76%). This pattern motivates a new experiment on contradictions with identical quantities.

**Familiar words.** In a separate diagnostic with no unknown tokens in either vocabulary (494 and 517), raw unsupported errors increased from 50 to 55 of 144. The earlier vote passed one unsupported alteration in 48. The new vote passed none, but returned only 10 of 48 complete drawings. Switching just the reviewer eliminated the unsupported return with either set of weights. The improvement depends on a hand-written veto.

A separate local recount checked 113,568 decisions on 4,056 requests, including all refusals. The additional familiar-word diagnostic and the post-study checks below do not enter the primary score.

## The same shafts with explicit field labels

**With supplied measurements.** After scoring, the [form diagnostic](scripts/check_shaft_forms.py) took all 96 new shaft targets and supplied the operation description, conventions, component labels and nine dimensions in a familiar order. Each set of three forms differed only in its insertion label. This uses the correct answers to write the inputs. It cannot count as recovery from the original language or as 288 independent designs.

| Insertion label | Expected | Unknown 494 / 517 | Gen-69 raw correct | Gen-70 raw correct | Gen-69 vote correct | Gen-70 vote correct | Parser correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Barrel length | Draft | 0% / 0% | 288/288 | 288/288 | 96/96 | 96/96 | 0/96 |
| Length of each bush inside the housing | Draft | 0% / 0% | 288/288 | 288/288 | 0/96 | 96/96 | 0/96 |
| Bushing length | Ask | 0% / 0% | 0/288 | 0/288 | 0/96 | 96/96 | 96/96 |

The earlier reviewer withheld the second clear form and accepted the ambiguous form. Both raw networks guessed on every ambiguous request (494 and 517 entries, 0% unknown). The new review check distinguished all three labels. Every number is still supplied. The contrast with the original descriptions shows how strongly performance depends on presentation. For a draft today, use [separate dimension lines](TEXT_DESIGN.md#when-a-bushing-length-is-unclear) and check each value and fit.

## Priorities for the next experiment

1. Give the model paired descriptions with the same nine numbers, varying the component labels, insertion wording, clause order and whether the specification contradicts itself. Keep both versions together when splitting the data.
2. Test whether a model can point to the exact supporting phrase for each field or ask specifically about one ambiguous phrase. Compare it with the rule reviewer and the unchanged Gen-70 weights. Keep the final veto and manual inspection.
3. Collect independent, consented descriptions locally. Evaluate unseen writing styles and the same drawings in structured form separately before increasing model size. Treat every Gen-70 panel as exposed from now on.

## What changed

**Training.** The text branch still predicts 15 legal programs across four families. The release preserves all 340,000 Gen-69 requests and adds 40,000 complete descriptions, each paired with a request needing clarification. The additions include 20,000 shafts, 12,000 planters, 4,000 plates and 4,000 ring assemblies. The alterations include 24,000 unsupported features, 8,000 conflicting measurements and 8,000 omissions. Unsupported cases preserve the numbers. Conflicts add a competing quantity, and omissions remove a labelled quantity. This gives limited supervision for ambiguity when all the numbers remain present.

The 420,000 distinct training texts include 292,200 complete descriptions of 262,200 different graphs and 127,800 negative requests. All quantities were retained. The longest training input had 132 tokens. The maximum inference length remains 192. All complete training drawings passed source-value reconstruction and analytical geometry checks. The combination of spiral relief, drains and a saucer stays out of training. The training code did not build all training solids.

**Raw network.** Each seed starts from scratch. The Gen-69 architecture, optimizer and loss terms stay fixed. The four-block encoder uses width 192, six attention heads, two local convolutions, BF16 and 4.5% eligible word masking. Vocabulary increases from 494 to 517 entries, including three special symbols. Each seed sees 3,360,000 presentations in eight epochs and makes 13,128 updates at batch size 256. The comparison changes the corpus, vocabulary, seed and number of updates together.

**With supplied measurements.** Each number is a placeholder for the network. The network predicts the role and component. The program copies the stated value, applies unit, clearance and direction conventions, and computes linked dimensions using fixed formulas. Matching these values tests assignment. It says nothing about manufacturing accuracy.

**Review.** The new rule checks the housing length and the inserted portion of each bushing against separate labelled sources. A reference to the housing can describe the location of a bushing. An unqualified bushing length can include the flange. The reviewer can ask for separate measurements and can reject some unsupported locations, component counts and cross-family features. It keeps existing checks on wall labels, fits, units, direction, unfamiliar words and CAD validity. It cannot supply or repair a missing value. The CLI can explain which shaft measurement is needed when the user explicitly names the shaft and bushings.

## How to read the evidence

The [primary challenge](formacad/eval/design_references.py) was written independently from the schema and geometry constraints, without access to the models, reviewers, training templates or earlier evaluations. Its 192 complete descriptions cover all 15 programs. Each has one matched negative. There are 64 omissions, 64 unsupported changes and 64 conflicts. Of the omissions, 52 remove a number and 12 keep every number but leave the insertion ambiguous. The 48 shaft and 24 planter swap pairs exchange the labels of two measurements while retaining the numerical sequence. The 24 plates and 24 rings are unpaired across complete requests. The held-out descriptions and the training release share neither exact text nor complete targets, including a comparison with sorted plate axes.

The 3,672 earlier descriptions are exposed development data. Gen-69 retains its original three-vote threshold of 0.999. The Gen-70 selection rule considers only unanimous whole-graph votes at 0.8, 0.9, 0.95, 0.99 or 0.999. Among thresholds with zero incorrect development drafts it maximizes correct returned drafts and breaks ties toward the stricter threshold. If none qualifies, all drafts are withheld. The primary panel, code, prior weights and training release are fingerprinted before controls. The prior vote and prior predictions with the new reviewer are controls prepared before Gen-70 calibration. Gen-70 checkpoints and the development policy are locked before fresh Gen-70 inference. The two reviewer substitutions change only the reviewer for a given generation. Suppressing component or issue scores at inference does not measure retraining without those objectives.

The primary outcome is the change in exact voted drafts per complete request. Each paired 95% interval uses 2,000 resamples within family, keeping the swap twins together and holding seeds fixed. The 192 complete requests represent 120 groups. The intervals measure variation among synthetic requests. They cannot establish transfer across writers or account for retraining uncertainty.

Promotion requires a positive lower bound on the primary change, zero wrong voted drafts on both fresh halves, at least 90% raw exact for every seed in every fresh family, no increase in raw wrong drafts on fresh negatives, and voted gains on the new and all three earlier shaft panels. The earlier panels serve as regression checks.

A [separate synthetic diagnostic](formacad/eval/design_familiar.py) tests 48 new pairs with identical numbers and zero unknown tokens in either vocabulary. Each changes a supported description into an unsupported one. It covers all 15 programs. It uses the two locked operating points, contributes nothing to threshold selection and stays outside the primary outcome. Separate AI assistants wrote the two synthetic challenges using the common design schema and geometry constraints. Neither counts as a human study.

## Geometry and repeatability

**With supplied measurements.** All 192 complete drawings and all 192 linked revisions built and passed direct geometry checks, including targets missed or withheld by the text systems. Revisions increased the main diameter or plate length by 2 mm.

**STEP round-trip.** All 192 initial drawings and 192 revisions reopened and passed the independent drawing checks. The [shaft swap test](scripts/check_shaft_swaps.py) also inspected both directions of all 48 shaft pairs. All 96 original and all 96 revised assemblies passed. Changing the bushing and housing walls together preserved the outside diameter and the nominal fit. Reopening the stale assembly against the opposite drawing rejected 96/96 stale files and identified every changed body. There were no timeouts or worker errors. These measurements reuse the same 96 shaft targets. They cannot establish production readiness.

**Prior replay.** For all 3,672 earlier descriptions the repeated Gen-69 predictions, review decisions and votes matched the earlier graphs, grades and reasons. Of 11,016 raw scores, 54 differed slightly. Of 11,016 individual reviews, 14 confidence scores differed. Of 3,672 votes, two confidence scores differed. The largest absolute difference was 0.00000167. None crossed a candidate threshold.

**Raw network, scan regression.** The 5,940-attempt Gen-64 recount and 30-case CPU replay matched the retained reports byte for byte. All 30 T1 predictions retained the same discrete structure across backends. Linear values were within 0.01 mm for 29/30, with a maximum backend difference of 0.286 mm. This measures reproducibility. No new scan training or fitting took place.

## Compute and privacy

One temporary on-demand RunPod RTX 4090 trained seeds 7000, 7001 and 7002 in 286.74, 286.26 and 286.25 seconds. Training took 859.25 GPU seconds in total, with peak reserved memory of 3,058 MiB. Each encoder has 2,337,857 trainable parameters. Three separate checkpoints contain 7,013,571 parameters altogether. Only the embedding table grew. There was no local training or timing pilot.

RunPod displayed a **$0.27** balance decrease against a $12 Gen-70 cap and an $11 shutdown threshold. The window from before deployment to the shutdown request was 1,086 seconds. At the quoted $0.89 per GPU hour plus $0.012 per hour for 85 GB of container disk, this is about $0.27. Including all 1,195 seconds through local confirmation gives a conservative $0.30 estimate. This is a balance observation and a rate calculation. No itemized invoice was available. The Pod was removed, no persistent volume was attached and billing showed **$0.000/hour**. The temporary public key override was removed and the local key agent stopped. The spending authorization ended with this run.

Only 18 allowlisted training source and dependency files plus temporary setup code went to the worker. It generated the synthetic data from source. All prior weights, real meshes, human responses, study manifests and evaluation panels stayed local. Before shutdown, the local verifier matched all seven downloaded files against the worker’s SHA-256 values, compared the generated release byte for byte, checked model structure, finite tensors, training fingerprints and schedules under restricted loading, and exercised CPU inference.

The [first GitHub run](https://github.com/andrea-mucci/FormaCAD/actions/runs/49752015712) identified two failures in the older writer command tests. The CLI had started passing unused options. Restoring generation-specific option forwarding fixed the original tests. A new test covers the same privacy threshold for Gen-70. This change is outside the frozen prediction and evaluation code. Ten local review commands reached 58 package modules and zero evaluation imports.

**Local conditions.** Over 1,961 one-second observations during preparation, testing and evaluation, package temperature had a median of 93 °C, a 95th percentile of 98 °C and a peak of 100 °C. There were 44 samples at 100 °C despite thermal pauses. The monitor observes the whole laptop, including unrelated activity. The system profile remained unchanged.

## Results by method

Each cell gives **correct / attempted (incorrect drafts)**. A complete request needs the exact graph. Withholding is correct on a negative. Raw and individual review pool three seeds, while each vote returns one decision. Reviewer substitutions keep the weights, vocabulary and confidence threshold fixed. Unknown-token rates use 494 entries for Gen-69 and 517 for Gen-70. The six deterministic controls use the Gen-70 input stream without learning a vocabulary.

### New requests

| Method | Plate | Ring | Planter | Shaft | Complete | Negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 494 / 517 | 2.93% / 2.93% | 4.52% / 4.52% | 3.27% / 2.87% | 4.01% / 3.71% | 3.85% / 3.59% | 4.22% / 3.87% |
| Fixed graph | 0/24 (24) | 0/24 (24) | 0/48 (48) | 0/96 (96) | 0/192 (192) | 0/192 (192) |
| Nearest graph | 0/24 (21) | 0/24 (18) | 0/48 (40) | 0/96 (88) | 0/192 (167) | 47/192 (145) |
| Aligned | 7/24 (4) | 5/24 (13) | 6/48 (15) | 4/96 (82) | 22/192 (114) | 119/192 (73) |
| Aligned + direction | 7/24 (4) | 5/24 (13) | 8/48 (13) | 4/96 (82) | 24/192 (112) | 119/192 (73) |
| Aligned + direction + fit | 7/24 (4) | 4/24 (1) | 8/48 (10) | 4/96 (57) | 23/192 (72) | 139/192 (53) |
| Label parser | 5/24 (0) | 2/24 (0) | 4/48 (0) | 0/96 (0) | 11/192 (0) | 190/192 (2) |
| Gen-69 raw | 47/72 (0) | 23/72 (0) | 53/144 (2) | 2/288 (0) | 125/576 (2) | 551/576 (25) |
| Gen-69 review | 18/72 (0) | 4/72 (0) | 12/144 (0) | 0/288 (0) | 34/576 (0) | 576/576 (0) |
| Gen-69 vote | 3/24 (0) | 0/24 (0) | 4/48 (0) | 0/96 (0) | 7/192 (0) | 192/192 (0) |
| Gen-69 with new reviewer | 5/24 (0) | 0/24 (0) | 4/48 (0) | 0/96 (0) | 9/192 (0) | 192/192 (0) |
| Gen-70 without owner | 49/72 (0) | 22/72 (0) | 63/144 (7) | 5/288 (2) | 139/576 (9) | 553/576 (23) |
| Gen-70 without issue | 49/72 (0) | 22/72 (0) | 63/144 (7) | 5/288 (2) | 139/576 (9) | 553/576 (23) |
| Gen-70 raw | 49/72 (0) | 22/72 (0) | 63/144 (7) | 5/288 (2) | 139/576 (9) | 553/576 (23) |
| Gen-70 review | 28/72 (0) | 4/72 (0) | 12/144 (0) | 0/288 (0) | 44/576 (0) | 575/576 (1) |
| Gen-70 with old reviewer | 5/24 (0) | 0/24 (0) | 4/48 (0) | 0/96 (0) | 9/192 (0) | 192/192 (0) |
| Gen-70 vote | 8/24 (0) | 0/24 (0) | 4/48 (0) | 0/96 (0) | 12/192 (0) | 192/192 (0) |

### Matched changes

| Method | Omission | Conflict | Unsupported | Quantity removed | Explicit insertion | Unclear length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 494 / 517 | 3.40% / 3.19% | 4.72% / 4.35% | 4.37% / 3.92% | 3.59% / 3.36% | 3.67% / 3.29% | 2.85% / 2.65% |
| Fixed graph | 0/64 (64) | 0/64 (64) | 0/64 (64) | 0/52 (52) | 0/12 (12) | 0/12 (12) |
| Nearest graph | 9/64 (55) | 21/64 (43) | 17/64 (47) | 9/52 (43) | 0/12 (11) | 0/12 (12) |
| Aligned | 50/64 (14) | 45/64 (19) | 24/64 (40) | 50/52 (2) | 0/12 (11) | 0/12 (12) |
| Aligned + direction | 50/64 (14) | 45/64 (19) | 24/64 (40) | 50/52 (2) | 0/12 (11) | 0/12 (12) |
| Aligned + direction + fit | 54/64 (10) | 48/64 (16) | 37/64 (27) | 50/52 (2) | 0/12 (8) | 4/12 (8) |
| Label parser | 64/64 (0) | 62/64 (2) | 64/64 (0) | 52/52 (0) | 0/12 (0) | 12/12 (0) |
| Gen-69 raw | 191/192 (1) | 187/192 (5) | 173/192 (19) | 156/156 (0) | 1/36 (0) | 35/36 (1) |
| Gen-69 review | 192/192 (0) | 192/192 (0) | 192/192 (0) | 156/156 (0) | 0/36 (0) | 36/36 (0) |
| Gen-69 vote | 64/64 (0) | 64/64 (0) | 64/64 (0) | 52/52 (0) | 0/12 (0) | 12/12 (0) |
| Gen-69 with new reviewer | 64/64 (0) | 64/64 (0) | 64/64 (0) | 52/52 (0) | 0/12 (0) | 12/12 (0) |
| Gen-70 without owner | 191/192 (1) | 177/192 (15) | 185/192 (7) | 156/156 (0) | 2/36 (0) | 35/36 (1) |
| Gen-70 without issue | 191/192 (1) | 177/192 (15) | 185/192 (7) | 156/156 (0) | 2/36 (0) | 35/36 (1) |
| Gen-70 raw | 191/192 (1) | 177/192 (15) | 185/192 (7) | 156/156 (0) | 2/36 (0) | 35/36 (1) |
| Gen-70 review | 192/192 (0) | 191/192 (1) | 192/192 (0) | 156/156 (0) | 0/36 (0) | 36/36 (0) |
| Gen-70 with old reviewer | 64/64 (0) | 64/64 (0) | 64/64 (0) | 52/52 (0) | 0/12 (0) | 12/12 (0) |
| Gen-70 vote | 64/64 (0) | 64/64 (0) | 64/64 (0) | 52/52 (0) | 0/12 (0) | 12/12 (0) |

### Exposed development requests

| Method | Shafts 67 | Shafts 68 | Shafts 69 | All complete | All negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unknown 494 / 517 | 1.17% / 0.94% | 0.18% / 0.18% | 0.95% / 0.95% | 2.49% / 2.40% | 1.62% / 1.58% |
| Fixed graph | 0/48 (48) | 0/48 (48) | 0/96 (96) | 0/2466 (2466) | 0/1206 (1206) |
| Nearest graph | 0/48 (48) | 0/48 (46) | 0/96 (72) | 0/2466 (2129) | 207/1206 (999) |
| Aligned | 10/48 (26) | 9/48 (24) | 14/96 (54) | 956/2466 (576) | 920/1206 (286) |
| Aligned + direction | 10/48 (26) | 9/48 (24) | 14/96 (54) | 958/2466 (574) | 922/1206 (284) |
| Aligned + direction + fit | 10/48 (17) | 17/48 (15) | 30/96 (24) | 975/2466 (312) | 964/1206 (242) |
| Label parser | 0/48 (0) | 0/48 (0) | 0/96 (0) | 1005/2466 (4) | 1095/1206 (111) |
| Gen-69 raw | 0/144 (0) | 107/144 (7) | 262/288 (2) | 6276/7398 (120) | 3457/3618 (161) |
| Gen-69 review | 0/144 (0) | 71/144 (0) | 46/288 (0) | 4305/7398 (0) | 3610/3618 (8) |
| Gen-69 vote | 0/48 (0) | 19/48 (0) | 12/96 (0) | 1058/2466 (0) | 1206/1206 (0) |
| Gen-69 with new reviewer | 0/48 (0) | 27/48 (0) | 66/96 (0) | 1153/2466 (0) | 1206/1206 (0) |
| Gen-70 without owner | 1/144 (2) | 115/144 (4) | 274/288 (6) | 6359/7398 (92) | 3464/3618 (154) |
| Gen-70 without issue | 1/144 (2) | 119/144 (4) | 274/288 (6) | 6372/7398 (92) | 3466/3618 (152) |
| Gen-70 raw | 1/144 (2) | 115/144 (4) | 274/288 (6) | 6357/7398 (92) | 3466/3618 (152) |
| Gen-70 review | 0/144 (0) | 99/144 (0) | 262/288 (0) | 4656/7398 (0) | 3618/3618 (0) |
| Gen-70 with old reviewer | 0/48 (0) | 25/48 (0) | 16/96 (0) | 1350/2466 (0) | 1206/1206 (0) |
| Gen-70 vote | 0/48 (0) | 33/48 (0) | 88/96 (0) | 1496/2466 (0) | 1206/1206 (0) |

### Replication and paired changes

The first two count columns give correct decisions by seed. Changes are percentage points with paired 95% intervals. The last two columns replace the old reviewer with the new one on the same three predictions at that generation’s threshold.

| Group | Unknown 494 / 517 | Requests | Gen-69 raw | Gen-70 raw | Raw change | Voted change | Reviewer on 69 | Reviewer on 70 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plate | 2.93% / 2.93% | 24 | 18, 12, 17 | 17, 14, 18 | +2.78 [+0.00, +6.94] | +20.83 [+4.17, +37.50] | +8.33 [+0.00, +20.83] | +12.50 [+0.00, +25.00] |
| Ring | 4.52% / 4.52% | 24 | 8, 6, 9 | 6, 11, 5 | -1.39 [-15.28, +11.15] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Planter | 3.27% / 2.87% | 48 | 19, 15, 19 | 20, 21, 22 | +6.94 [-0.00, +15.28] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Shaft | 4.01% / 3.71% | 96 | 0, 0, 2 | 0, 2, 3 | +1.04 [+0.00, +2.78] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Complete | 3.85% / 3.59% | 192 | 45, 33, 47 | 43, 48, 48 | +2.43 [-0.17, +5.03] | +2.60 [+1.04, +4.69] | +1.04 [+0.00, +2.60] | +1.56 [+0.00, +3.12] |
| Negative | 4.22% / 3.87% | 192 | 184, 188, 179 | 183, 186, 184 | +0.35 [-1.56, +2.26] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

### Component swaps and requests for clarification

The wall columns require both exchanged fields in both descriptions and the correct operation lists. The graph columns require two complete exact drawings. A matched pair requires an exact draft and a refusal of its negative. A generic refusal earns no missing-field credit.

| Method | Shaft walls | Shaft graphs | Planter side and floor | Planter graphs | Matched pair | Correct field | Wrong field |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unknown 494 / 517 | 4.01% / 3.71% | 4.01% / 3.71% | 3.27% / 2.87% | 3.27% / 2.87% | 3.85% / 3.59% complete, 4.22% / 3.87% negative | 3.40% / 3.19% | 3.40% / 3.19% |
| Fixed graph | 0/48 | 0/48 | 0/24 | 0/24 | 0/192 | 0/64 | 0/64 |
| Nearest graph | 0/48 | 0/48 | 0/24 | 0/24 | 0/192 | 0/64 | 0/64 |
| Aligned | 9/48 | 1/48 | 3/24 | 2/24 | 10/192 | 0/64 | 0/64 |
| Aligned + direction | 9/48 | 1/48 | 3/24 | 3/24 | 12/192 | 0/64 | 0/64 |
| Aligned + direction + fit | 4/48 | 1/48 | 3/24 | 3/24 | 11/192 | 0/64 | 0/64 |
| Label parser | 0/48 | 0/48 | 2/24 | 2/24 | 9/192 | 0/64 | 0/64 |
| Gen-69 raw | 1/144 | 1/144 | 26/72 | 25/72 | 107/576 | 62/192 | 13/192 |
| Gen-69 review | 0/144 | 0/144 | 6/72 | 6/72 | 34/576 | 62/192 | 13/192 |
| Gen-69 vote | 0/48 | 0/48 | 2/24 | 2/24 | 7/192 | 19/64 | 1/64 |
| Gen-69 with new reviewer | 0/48 | 0/48 | 2/24 | 2/24 | 9/192 | 19/64 | 1/64 |
| Gen-70 without owner | 3/144 | 2/144 | 34/72 | 31/72 | 125/576 | 76/192 | 20/192 |
| Gen-70 without issue | 3/144 | 2/144 | 34/72 | 31/72 | 125/576 | 85/192 | 30/192 |
| Gen-70 raw | 3/144 | 2/144 | 34/72 | 31/72 | 125/576 | 76/192 | 20/192 |
| Gen-70 review | 0/144 | 0/144 | 6/72 | 6/72 | 44/576 | 76/192 | 20/192 |
| Gen-70 with old reviewer | 0/48 | 0/48 | 2/24 | 2/24 | 9/192 | 25/64 | 7/64 |
| Gen-70 vote | 0/48 | 0/48 | 2/24 | 2/24 | 12/192 | 25/64 | 7/64 |

### Familiar vocabulary diagnostic

Vocabulary 494 / 517, both 0% unknown. Each pair keeps the quantities unchanged. A paired success needs both an exact design and rejection of the unsupported alteration. These requests are separate from the primary comparison.

| Method | Complete | Wrong on unsupported | Both correct |
| --- | ---: | ---: | ---: |
| Fixed graph | 0/48 (48) | 48/48 | 0/48 |
| Nearest graph | 0/48 (46) | 43/48 | 0/48 |
| Aligned | 26/48 (16) | 36/48 | 3/48 |
| Aligned + direction | 23/48 (16) | 33/48 | 3/48 |
| Aligned + direction + fit | 23/48 (16) | 33/48 | 3/48 |
| Label parser | 13/48 (0) | 5/48 | 8/48 |
| Gen-69 raw | 67/144 (2) | 50/144 | 19/144 |
| Gen-69 vote | 7/48 (0) | 1/48 | 6/48 |
| Gen-69 with new reviewer | 7/48 (0) | 0/48 | 7/48 |
| Gen-70 raw | 68/144 (1) | 55/144 | 15/144 |
| Gen-70 with old reviewer | 10/48 (0) | 1/48 | 9/48 |
| Gen-70 vote | 10/48 (0) | 0/48 | 10/48 |

### Review risk and coverage

Conditional error divides all incorrect drafts by all returned drafts. A dash means none returned. Only the unanimous development curves were eligible for selection. The alternatives are diagnostic.

**Development** · vocabulary 517 · 2.13% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 1627 | 0 | 0 | 1627/3672 | 44.31% | 0.00% |
| 2 | 0.9 | 1603 | 0 | 0 | 1603/3672 | 43.65% | 0.00% |
| 2 | 0.95 | 1586 | 0 | 0 | 1586/3672 | 43.19% | 0.00% |
| 2 | 0.99 | 1530 | 0 | 0 | 1530/3672 | 41.67% | 0.00% |
| 2 | 0.999 | 1400 | 0 | 0 | 1400/3672 | 38.13% | 0.00% |
| 3 | 0.8 | 1496 | 0 | 0 | 1496/3672 | 40.74% | 0.00% |
| 3 | 0.9 | 1467 | 0 | 0 | 1467/3672 | 39.95% | 0.00% |
| 3 | 0.95 | 1425 | 0 | 0 | 1425/3672 | 38.81% | 0.00% |
| 3 | 0.99 | 1332 | 0 | 0 | 1332/3672 | 36.27% | 0.00% |
| 3 | 0.999 | 1144 | 0 | 0 | 1144/3672 | 31.15% | 0.00% |

**Fresh** · vocabulary 517 · 3.73% unknown

| Votes | Minimum | Correct drafts | Wrong on complete | Wrong on negative | Returned / attempted | Returned fraction | Conditional error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.8 | 15 | 0 | 0 | 15/384 | 3.91% | 0.00% |
| 2 | 0.9 | 15 | 0 | 0 | 15/384 | 3.91% | 0.00% |
| 2 | 0.95 | 15 | 0 | 0 | 15/384 | 3.91% | 0.00% |
| 2 | 0.99 | 15 | 0 | 0 | 15/384 | 3.91% | 0.00% |
| 2 | 0.999 | 13 | 0 | 0 | 13/384 | 3.39% | 0.00% |
| 3 | 0.8 | 12 | 0 | 0 | 12/384 | 3.12% | 0.00% |
| 3 | 0.9 | 12 | 0 | 0 | 12/384 | 3.12% | 0.00% |
| 3 | 0.95 | 12 | 0 | 0 | 12/384 | 3.12% | 0.00% |
| 3 | 0.99 | 12 | 0 | 0 | 12/384 | 3.12% | 0.00% |
| 3 | 0.999 | 11 | 0 | 0 | 11/384 | 2.86% | 0.00% |

### Role assignment with supplied measurements

Exact counts include every required value, including any withheld. Bound counts require matching operations. Mean absolute error is conditional on binding. Lengths are in millimetres, angles in degrees and counts unitless. Clearance is diametral for shaft and ring assemblies and radial for saucers.

#### Raw predictions and original controls

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 517 at 3.59% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| b · Nearest graph | 517 at 3.59% | 0/60, 30, 13.05 | 0/144, 83, 0.4873 | 0/12, 4, 3.225 |
| c · Aligned retrieval | 517 at 3.59% | 24/60, 30, 5.137 | 48/144, 83, 8.657 | 3/12, 4, 49.16 |
| d · Rule parser | 517 at 3.59% | 2/60, 2, 0 | 2/144, 2, 0 | 1/12, 1, 0 |
| e · Gen-69 | 494 at 3.85% | 55/180, 55, 0 | 59/432, 59, 0 | 16/36, 16, 0 |
| f · Gen-70 | 517 at 3.59% | 68/180, 68, 0 | 67/432, 69, 0.006087 | 17/36, 17, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 517 at 3.59% | 0/180, 0, — | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 517 at 3.59% | 0/180, 101, 18.8 | 0/24, 7, 2.857 | 0/96, 58, 1.903 |
| c · Aligned retrieval | 517 at 3.59% | 61/180, 101, 24.51 | 7/24, 7, 0 | 42/96, 58, 3.146 |
| d · Rule parser | 517 at 3.59% | 7/180, 7, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-69 | 494 at 3.85% | 96/540, 96, 0 | 13/72, 13, 0 | 2/288, 2, 0 |
| f · Gen-70 | 517 at 3.59% | 114/540, 116, 0.9945 | 25/72, 25, 0 | 7/288, 7, 0 |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 517 at 3.59% | 0/48, 0, — | 0/168, 0, — | 0/12, 0, — |
| b · Nearest graph | 517 at 3.59% | 0/48, 21, 1.912 | 1/168, 97, 14.49 | 0/12, 5, 11.58 |
| c · Aligned retrieval | 517 at 3.59% | 13/48, 21, 28.62 | 53/168, 97, 19.68 | 4/12, 5, 3.282 |
| d · Rule parser | 517 at 3.59% | 4/48, 4, 0 | 6/168, 6, 0 | 0/12, 0, — |
| e · Gen-69 | 494 at 3.85% | 55/144, 55, 0 | 80/504, 80, 0 | 19/36, 19, 0 |
| f · Gen-70 | 517 at 3.59% | 69/144, 70, 0.035 | 97/504, 99, 1.165 | 21/36, 21, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 517 at 3.59% | 0/120, 6, 73.62 | 0/24, 0, — | 0/96, 0, — |
| b · Nearest graph | 517 at 3.59% | 0/120, 69, 25.86 | 0/24, 9, 5.222 | 0/96, 58, 3.657 |
| c · Aligned retrieval | 517 at 3.59% | 38/120, 69, 54.24 | 9/24, 9, 0 | 33/96, 58, 7.19 |
| d · Rule parser | 517 at 3.59% | 5/120, 5, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-69 | 494 at 3.85% | 49/360, 49, 0 | 14/72, 14, 0 | 2/288, 2, 0 |
| f · Gen-70 | 517 at 3.59% | 56/360, 56, 0 | 24/72, 24, 0 | 7/288, 7, 0 |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 517 at 3.59% | 0/96, 0, — | 0/24, 6, 10.03 | 0/120, 0, — |
| b · Nearest graph | 517 at 3.59% | 2/96, 58, 17.85 | 0/24, 11, 4.364 | 0/120, 76, 0.03338 |
| c · Aligned retrieval | 517 at 3.59% | 35/96, 58, 27 | 9/24, 11, 16.28 | 43/120, 76, 10.01 |
| d · Rule parser | 517 at 3.59% | 0/96, 0, — | 5/24, 5, 0 | 2/120, 2, 0 |
| e · Gen-69 | 494 at 3.85% | 2/288, 2, 0 | 47/72, 47, 0 | 25/360, 25, 0 |
| f · Gen-70 | 517 at 3.59% | 7/288, 7, 0 | 49/72, 49, 0 | 27/360, 29, 0.01448 |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Fixed graph | 517 at 3.59% | 0/24, 0, — | 0/168, 0, — | 0/24, 6, 38.6 |
| b · Nearest graph | 517 at 3.59% | 0/24, 9, 52.33 | 0/168, 97, 1.866 | 0/24, 11, 16.54 |
| c · Aligned retrieval | 517 at 3.59% | 5/24, 9, 43.42 | 57/168, 97, 9.109 | 10/24, 11, 7.591 |
| d · Rule parser | 517 at 3.59% | 0/24, 0, — | 6/168, 6, 0 | 5/24, 5, 0 |
| e · Gen-69 | 494 at 3.85% | 12/72, 14, 25.37 | 80/504, 80, 0 | 47/72, 47, 0 |
| f · Gen-70 | 517 at 3.59% | 20/72, 24, 29.6 | 98/504, 99, 0.02475 | 49/72, 49, 0 |

#### Voted drafts and controls for fit and direction

| Text method | Vocabulary at unknown rate | bore · exact, bound, MAE | clearance · exact, bound, MAE | depth · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 517 at 3.59% | 24/60, 30, 5.137 | 48/144, 83, 8.657 | 3/12, 4, 49.16 |
| b · Direction retrieval | 517 at 3.59% | 24/60, 30, 5.137 | 48/144, 83, 8.657 | 3/12, 4, 49.16 |
| c · Fit + direction retrieval | 517 at 3.59% | 13/60, 16, 5.561 | 43/144, 43, 0 | 3/12, 4, 49.16 |
| d · Rule parser | 517 at 3.59% | 2/60, 2, 0 | 2/144, 2, 0 | 1/12, 1, 0 |
| e · Gen-69 vote | 494 at 3.85% | 0/60, 0, — | 0/144, 0, — | 0/12, 0, — |
| f · Gen-70 vote | 517 at 3.59% | 3/60, 3, 0 | 0/144, 0, — | 2/12, 2, 0 |

| Text method | Vocabulary at unknown rate | diameter · exact, bound, MAE | drains · exact, bound, MAE | flange · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 517 at 3.59% | 61/180, 101, 24.51 | 7/24, 7, 0 | 42/96, 58, 3.146 |
| b · Direction retrieval | 517 at 3.59% | 61/180, 101, 24.51 | 7/24, 7, 0 | 42/96, 58, 3.146 |
| c · Fit + direction retrieval | 517 at 3.59% | 37/180, 61, 26.69 | 6/24, 6, 0 | 22/96, 34, 4.771 |
| d · Rule parser | 517 at 3.59% | 7/180, 7, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-69 vote | 494 at 3.85% | 4/180, 4, 0 | 0/24, 0, — | 0/96, 0, — |
| f · Gen-70 vote | 517 at 3.59% | 6/180, 6, 0 | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | floor · exact, bound, MAE | height · exact, bound, MAE | inset · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 517 at 3.59% | 13/48, 21, 28.62 | 53/168, 97, 19.68 | 4/12, 5, 3.282 |
| b · Direction retrieval | 517 at 3.59% | 13/48, 21, 28.62 | 53/168, 97, 19.68 | 4/12, 5, 3.282 |
| c · Fit + direction retrieval | 517 at 3.59% | 12/48, 18, 33.21 | 31/168, 57, 26.24 | 4/12, 5, 3.282 |
| d · Rule parser | 517 at 3.59% | 4/48, 4, 0 | 6/168, 6, 0 | 0/12, 0, — |
| e · Gen-69 vote | 494 at 3.85% | 4/48, 4, 0 | 4/168, 4, 0 | 0/12, 0, — |
| f · Gen-70 vote | 517 at 3.59% | 4/48, 4, 0 | 4/168, 4, 0 | 3/12, 3, 0 |

| Text method | Vocabulary at unknown rate | length · exact, bound, MAE | ribs · exact, bound, MAE | shell · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 517 at 3.59% | 38/120, 69, 54.24 | 9/24, 9, 0 | 33/96, 58, 7.19 |
| b · Direction retrieval | 517 at 3.59% | 38/120, 69, 54.24 | 9/24, 9, 0 | 33/96, 58, 7.19 |
| c · Fit + direction retrieval | 517 at 3.59% | 27/120, 45, 49.28 | 9/24, 9, 0 | 17/96, 34, 7.285 |
| d · Rule parser | 517 at 3.59% | 5/120, 5, 0 | 0/24, 0, — | 0/96, 0, — |
| e · Gen-69 vote | 494 at 3.85% | 3/120, 3, 0 | 0/24, 0, — | 0/96, 0, — |
| f · Gen-70 vote | 517 at 3.59% | 8/120, 8, 0 | 0/24, 0, — | 0/96, 0, — |

| Text method | Vocabulary at unknown rate | span · exact, bound, MAE | thickness · exact, bound, MAE | tolerance · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 517 at 3.59% | 35/96, 58, 27 | 9/24, 11, 16.28 | 43/120, 76, 10.01 |
| b · Direction retrieval | 517 at 3.59% | 35/96, 58, 27 | 9/24, 11, 16.28 | 43/120, 76, 10.01 |
| c · Fit + direction retrieval | 517 at 3.59% | 21/96, 34, 27.43 | 9/24, 11, 16.28 | 28/120, 39, 5.604 |
| d · Rule parser | 517 at 3.59% | 0/96, 0, — | 5/24, 5, 0 | 2/120, 2, 0 |
| e · Gen-69 vote | 494 at 3.85% | 0/96, 0, — | 3/24, 3, 0 | 0/120, 0, — |
| f · Gen-70 vote | 517 at 3.59% | 0/96, 0, — | 8/24, 8, 0 | 0/120, 0, — |

| Text method | Vocabulary at unknown rate | twist · exact, bound, MAE | wall · exact, bound, MAE | width · exact, bound, MAE |
| --- | ---: | ---: | ---: | ---: |
| a · Aligned retrieval | 517 at 3.59% | 5/24, 9, 43.42 | 57/168, 97, 9.109 | 10/24, 11, 7.591 |
| b · Direction retrieval | 517 at 3.59% | 9/24, 9, 0 | 57/168, 97, 9.109 | 10/24, 11, 7.591 |
| c · Fit + direction retrieval | 517 at 3.59% | 9/24, 9, 0 | 31/168, 57, 12.38 | 10/24, 11, 7.591 |
| d · Rule parser | 517 at 3.59% | 0/24, 0, — | 6/168, 6, 0 | 5/24, 5, 0 |
| e · Gen-69 vote | 494 at 3.85% | 0/24, 0, — | 4/168, 4, 0 | 3/24, 3, 0 |
| f · Gen-70 vote | 517 at 3.59% | 0/24, 0, — | 4/168, 4, 0 | 8/24, 8, 0 |

## Reproduction

Use this revision with the pinned CPU environment and a fresh private directory outside the checkout for `ROOT`. Set `OLD` to a trusted calibrated Gen-69 directory. The previous checkpoint hashes and policy are inputs. Use only local, private directories for evaluation.

```bash
umask 077
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m scripts.train_assemblies --scope "$ROOT/prepared" --prepare
python -m scripts.dialogue_benchmark --scope "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
python -m scripts.check_familiar "$OLD" "$ROOT/prepared" "$ROOT/benchmark" --prepare
python -m scripts.check_shaft_swaps --scope
```

Only on an authorized temporary RunPod GPU, use the GPU lock file and a fresh output directory outside the worker source tree. No evaluation code, requests, weights or manifests need uploading. The worker regenerates all training examples.

```bash
python -m scripts.train_assemblies --scope "$WORK/output" --temporary --train
```

Copy the release and three pairs of checkpoint and JSON files into a private `MODELS` directory. Check all seven hashes against the worker, compare the release and verify the schedules, tensors and model fingerprints locally. Terminate the worker and confirm zero remaining spend. Different hardware or library versions can produce different weights.

```bash
cmp "$ROOT/prepared/release.json" "$MODELS/release.json"
python -m scripts.train_assemblies --scope "$MODELS" --verify
```

Run the following locally. The first scoring command selects and saves the development policy, then performs fresh inference. The next command independently recounts grades, reviewer substitutions, calibration, paired outcomes and promotion checks. The familiar vocabulary diagnostic uses the same fixed policy. Use `--verify` in place of `--score` on both studies for a full replay with existing artifacts.

```bash
python -m scripts.dialogue_benchmark --scope "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.check_dialogue --scope "$OLD" "$MODELS" "$ROOT/benchmark"
cp -n "$ROOT/benchmark/review.json" "$MODELS/review.json"
cmp "$ROOT/benchmark/review.json" "$MODELS/review.json"
python -m scripts.check_familiar "$OLD" "$MODELS" "$ROOT/benchmark" --score
python -m scripts.report_references "$OLD" "$MODELS" "$ROOT/benchmark"
python -m scripts.check_shaft_forms "$OLD" "$MODELS"
```

See the [local design command](TEXT_DESIGN.md), [linked shaft example](MECHANISM.md) and [offline writing study](WRITER_EVALUATION.md). Keep weights, responses, evidence and manifests outside version control.
