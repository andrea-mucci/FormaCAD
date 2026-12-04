# Cross-feature wording evaluation

The [comparison](results/gen9/wording9.json) runs Gen-8, integrated Gen-9 and isolated Gen-9 on 240 requests. Isolated mode includes decoding, evidence checks and geometry validation. [Raw pointer tests](cadbench/pointers9.py) address a different question about the learned predictions before the full review pipeline.

## Results

| New cases | Gen-8 | Gen-9 isolated | Gen-9 integrated |
|---|---:|---:|---:|
| Conversational | 1/10 | 5/10 | 5/10 |
| Deferred fields | 0/10 | 5/10 | 5/10 |
| Labelled dimensions | 8/10 | 10/10 | 8/10 |
| Switched sources | 0/4 | 2/4 | 2/4 |
| Both variants of a source pair | 0/4 | 2/4 | 2/4 |
| Blocked controls | 20/20 | 20/20 | 20/20 |
| Both valid original and blocked control | 6/20 | 13/20 | 12/20 |
| Exact live links recovered | 14/46 | 31/46 | 31/46 |

Integrated Gen-9 verified 20 of the 34 new valid requests, up from nine. All eleven gains came from the new reader. The integrated pipeline refused twelve valid requests and asked blocking questions on two labelled descriptions. Its leading design was correct in both questions. It refused nineteen controls and asked once. Every returned link in a direct answer on the new valid requests matched the target.

Both source variants passed for layouts one and two. In the first, the hole and boss begin with equal Y coordinates. Changing which one drives the window produces two different window movements after editing. The other successful pair switches a pocket diameter between a boss and a hole. Neither variant passed in layouts three and four.

On the earlier Gen-8 set, integrated performance improved from 16 to 20 of 24 valid descriptions. The twelve Gen-7 wording examples rose from nine to ten matches. The full pipeline retained all 128 synthetic programs, while the isolated Gen-9 reader verified 37. Across all 240 rows, integrated Gen-9 lost no previous passes and gave no wrong direct answers. Refusals still limit coverage.

## What changed

A separate AI agent wrote and froze [54 new prompts](cadbench/wording9_cases.py) before inspecting the Gen-9 reader. Their source digest is pinned in the runner. All begin with a dimensioned rectangular plate in millimetres. The requests introduce two or three ordered features. Eight of the ten base layouts contain live links. The other two keep measurements independent.

* Ten conversational descriptions use less formal phrasing.
* Ten deferred descriptions give at least one earlier feature a dimension or link after introducing a later feature.
* Ten labelled descriptions provide the same designs with explicit axes, fields and numbered references.
* Four additional requests change one reference in a deferred description. Each redirects a field to a different earlier feature whose driving dimension starts at the same value. The nominal shape stays identical. The [tests](tests/test_wording9.py) check that the two expected solids diverge after editing.
* Twenty controls alter one phrase to introduce missing information, a contradiction, negation, invalid geometry, an unsupported relationship or an invalid source. A blocking question or refusal passes. A direct proposal fails.

The comparison reruns all 186 [Gen-8 wording cases](WORDING8.md) and checks Gen-8 predictions against their released records. Earlier probes were available during development. The new prompts are correlated variants of ten layouts. No volunteer wrote them. Treat future tuning on this public material as development.

## How to read the scores

A verified design needs a direct proposal with the expected named graph, including independent drivers and all formulas. The evaluator compares OCCT solids against the expected program before and after a distinct small perturbation to every independent parameter. When a graph differs, it reports the nominal comparison and skips the edit because the driver bindings can differ. An equivalent nominal shape with a different graph counts as a wrong direct answer. A blocking choice counts separately from a refusal.

Each suite reports the total number of expected links, the number predicted in direct answers and the number with exactly matching target, source, sign and offset. Counts cover valid requests only. Divide correct by predicted for precision, or by expected for recall. A refusal contributes all expected links to the recall denominator. Partial matches can earn link credit even when another field is wrong. Earlier specialized parsers can use other representations. This metric credits only matching named formulas.

The paired control score requires both a verified original and a blocked variant. The paired swap score requires verified graphs and edited solids for both possible sources. A refusal on both source variants cannot earn credit. These pairs reuse rows already counted in the suites.

The overlap audit compares all 54 new texts with each public multi-feature training generator after normalization. For Gen-8 and Gen-9 it also compares the exact token ID sequences for the supplied text, including numeric masking, aliases and unknown words. Inputs that fail scanning are counted separately. This check precedes any pipeline normalization. For the 34 valid rows, including repeated descriptions, the audit checks complete named graphs, graph structure without driver magnitudes and operation order. Similar phrases may still recur.

No new normalized text or complete graph repeated a public multi-feature training example. No scannable new input repeated a Gen-8 or Gen-9 training token sequence. Five requests failed scanning under Gen-8 and one under Gen-9. Gen-9 training covered all 34 operation sequences and 26 of the 34 structures when counting each description separately. This comparison mostly measures changes in wording and field placement.

## Where the reader abstained

A separate inspection passed each of the 34 valid new descriptions directly to `model9.predict` and checked the first rejected condition. This diagnostic bypasses the integrated pipeline and any wording transformations. The direct reader recovered 22 exact graphs and refused 12 requests.

* Seven refusals had a different number of predicted field mentions than the required slots. These included both missed source variants.
* Two descriptions used “in diameter” after a number. The scanner treated “in” as inches, which made the unit of the remaining bare numbers ambiguous.
* One description used a blocked plural feature name. One left a reference mention unaccounted for. In another, the predicted source disagreed with the named source.

The direct reader also decoded two geometrically impossible controls. They illustrate why the full comparison checks the solid after interpretation. These diagnostics were collected after freezing the model and prompts.

## Reproduce

From the repository root with the local environment installed, run

```sh
mkdir -p runs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m cadbench.wording9 --jobs 3 > runs/wording9.json
cmp runs/wording9.json results/gen9/wording9.json
```
