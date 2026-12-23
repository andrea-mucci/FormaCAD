# M1 · Design-route comparison · synthetic only

| Route | Split | All hidden checks, solvable | Wrong / marked pass | Controls handled | Three-turn edits | Median seconds | API cost |
|---|---|---:|---:|---:|---:|---:|---:|
| A · always refuse | Development | 0/32 | 0/0 | 8/8 | 0/6 | <0.001 | $0 |
| A · nearest example | Development | 24/32 | 15/39 | 0/8 | 0/6 | 0.044 | $0 |
| A · FCL/0.40, gear subset | Development | 0/2 | 0/0 | 0/1 | — | 0.025 | $0 |
| B1 · typed first draft | Pending | — | — | — | — | — | $0 |
| B2 · typed with repairs | Pending | — | — | — | — | — | $0 |
| D · isolated CadQuery | Pending | — | — | — | — | — | $0 |

## Failures first

**Retrieval passed 15 wrong requests locally out of 39 marked pass (38.5%).** It missed eight solvable requests, including all six edits. It mishandled all eight controls. Each trial stays in the denominator. The weak local check came from a retrieved example and covered the solid count. A subsequent safeguard for both model routes requires full XYZ extents and body count plus a feature measurement, in addition to the non-overlap check. With that rule all retrieval drafts lose their pass flag because the bank supplies only counts. This would give zero passes and an undefined false-pass rate. It does not show better design accuracy.

Retrieval matches development text by word-count cosine, excluding the current prefix, then replaces numbers by position. Its development checks include 118/136 correct XYZ dimensions, 26/26 body counts, 40/44 cylindrical wall counts, 32/46 volumes, 57/58 point probes, 8/8 pair distances and 6/6 interference checks. At least one success occurred on all 13 development types. All baselines asked zero questions. The nearest-minus-refusal difference is +75 percentage points. A single synthetic author cannot supply a between-author 95% interval. Times include scheduling and thermal pauses. An empty pass denominator is undefined.

**Audit replay.** Re-running both audit scripts and separately decoding the 72 stored paired responses reproduced 35/40 exact neutral drafts, zero wrong, five missing and 6/32 drafts on controls. Each model alone gave 37 exact and two wrong. Gemma drafted six controls, Qwen eight. Both versions use the auditor's frozen vocabulary. A separate name-to-tooth-count check found no swaps. The original count guard reduces six control drafts to three while keeping all 35 correct drafts. Comparing the number of literals with the number of filled fields cannot prove consumption. The older 11/40 includes simulated clarification. The 35 drafts still need any missing driver, lengths and fit conventions. Neither result establishes general design ability.

## Decision and cost

**No winner yet.** With 45 solvable tasks, a D lead of zero to two cases favors B2. Three or four calls for a hybrid development test and 20 new cases. Five or more favors D. Select the least expensive eligible model within two cases of the best. Strengthen checks above 15% wrong passes. Below 18 successes fix the largest failure class on development, then confirm on fresh cases. Preserve the thresholds of six successful types, half of edit sessions correct, median duration below 120 seconds and median model cost below $0.30.

No training, GPU rental or API spending. The M1-only cap is $25 with a $22 stop. Estimated charges at 500 calls per model and 3,500 input plus 2,200 output tokens per call are [Gemini 3.1 Flash-Lite](https://ai.google.dev/gemini-api/docs/pricing) $2.09, [GPT-5.4 mini](https://openai.com/index/introducing-gpt-5-4-mini-and-nano/) $6.26 and [Qwen3.8-27B on OpenRouter via ModelRun](https://openrouter.ai/qwen/qwen3.8-27b/) $1.89. The $10.24 estimate varies with response length and repair frequency. A complete run could exceed it. The private ledger reserves each call, charges usage, blocks on unknown cost and refuses a reservation reaching $22. Prices and account availability require checking before live calls.

## What this measures

The 40 development requests contain 32 designs. The 60 holdout requests contain 20 parts, seven curved or decorative designs, ten assemblies, eight three-turn edit sessions and 15 controls. Five of 18 solvable object types covering ten cases are absent from development. Both model routes get zero examples. All 77 reference designs have FDL constructions. This gives zero demonstrated needs for a code escape on these fixtures. Actual model requests for code are counted separately.

Across both panels all 804 geometric and 115 disposition checks accepted their positive witness and rejected a deliberate fault. The owner reviewed ten development checks. A single synthetic author created the panel. No human benchmark result is claimed. Solvable success requires every hidden check across every turn. Controls require an explicit question or refusal, at most two questions and no design, export or approval. Question relevance still needs human review. Failure classes are automatic triage, with unmatched refusals or omissions grouped under misread. Hidden checks never enter repair feedback. B1 is the first attempt at each turn of B2, conditioned on the same previous repaired revisions. Report single-turn results separately. The independent oracles measure limited geometric properties. Three-turn preservation covers the requested dimensions, volume and holes at each turn.

FDL and the CadQuery route share evidence positions, literal bindings, explicit unused reasons, assumptions and measured feedback. The code route requires the existing Bubblewrap launcher plus a syscall filter and a live denial probe. No host fallback. Mechanical scope includes Z-axis mates, one parent per component, sampled external gear clearance and selected poses. Nominal fit bands do not prove correct placement. The catalogue simplifies threads and bearing internals. Smooth lofts and sweeps do not establish sculptural design ability. STEP checks compare solid count, volume and extents. All previews require human review.

## Reproduction and consolidation

Use a private directory outside the checkout with mode 0700. Set `FORMACAD_M1_HOME` to the single accounting directory. The private consent map keys SHA-256 digests of the exact request or cumulative turn prefix to its scope and named vendor list. Keep keys in the environment. The CLI accepts only CLI-scoped text. For an offline replay supply `--document` and `--output` to `python -m formacad.assist "request"`. The editable master is JSON. A successful preview adds STEP, STL and SVG alongside assumptions and all check failures. Nothing is auto-approved.

Run `python -m scripts.m1 "$PANEL" prepare --reviewed-checks 10` after verification and owner review. Use action `A` for baselines or `B` and `D` with `--vendor` for authorized calls. Development is the default. Only tune there. Use action `seal` before `--split sealed`. A seal covers both panels, checks, references, prompts and runtime code. Exclusive journals prevent a second sealed run. No private inputs, journals, weights, credentials or manifests belong in Git.

**Legacy candidates after parity review** include the historical phrase readers, stacked worksheet sessions and version-specific scoring adapters. Preserve the tagged FCL comparator, kernel witnesses, security boundary and historical records. Nothing has been moved or deleted. See the [audit tracker](AUDIT_STATUS.md).
