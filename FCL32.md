# FCL/0.32 · Who drives whom?

**Keep the named-gear verifier available for supervised experiments. Use local search first.** The three fixed models together produced no additional verified designs over the local search. The initial frozen verifier completed zero designs. After revision, both routes completed 32/40 on the development replay. On a separate unseen set, local search assigned the correct roles in both directions for 4/12 pairs, up from zero. It completed 0/24 designs. The supervised default stays at FCL/0.20.

[Try a named pair](FCL.md#verify-a-named-gear-pair-in-fcl032) · [Proposal contract](formacad/fcl/component_proposals.py) · [Evidence checker](formacad/fcl/drive_evidence.py) · [Aggregate scorer](formacad/eval/fcl_component_proposals.py)

## What changed

The two named gears form a small directed graph. A declaration gives a gear its tooth count. An independent statement about power flow assigns the roles. Reversing the flow must exchange the two roles while retaining the other six measurements and their dependencies.

1. A fixed interpreter proposes two identifiers, the quoted counts, the sentences giving each count and one or two sentences establishing direction. It may abstain. A separate local search enumerates named declarations and tries both orders.
2. The checker verifies complete clauses against the original text. It checks case-sensitive names, distinct counts, direction, clause coverage and additional references outside the proposed evidence. Passive voice and receipt of power reverse the edge. A mesh alone gives no direction. The result retains original character positions and sentence numbers.
3. Each proposal must pass independently. No majority vote, size heuristic or order of appearance can establish ownership. Accept a unique verified interpretation. A new interpretation must preserve previous suggestions, citations and values. If it fails, fall back to the existing 0.31 worksheet. A fallback can still have suggestions of its own.
4. Only the deterministic reader handles dimensions, equations, clearance conventions and clarification. The previous answer token and revision checks remain in force. A proof cannot authorize CAD execution or manufacturing.

The supported grammar is bounded. It handles explicit relationships between two distinct named gears. It does not generally resolve pronouns, infer a power path across multiple shafts, or handle arbitrary paraphrases or larger gear trains.

## First frozen comparison

Two software agents produced 56 new synthetic requests without access to the reader. These comprised 16 reversed pairs, eight further design requests and 16 controls. The [first reader and scorer](https://github.com/andrea-mucci/FormaCAD/commit/9fd3b25) were frozen before inspection. The baseline was 0.31 at 7c01f62. All 168 generations were retained, one per model per request. No truncations occurred. The local arms use no tokenizer.

A role success requires both correct counts with their count sentence numbers. The pair succeeds only if both descriptions pass. A complete design needs all eight correct terms and citations with no open question, unresolved sentence or waiting field. Controls fail if either role is exposed. Control holds receive no completion credit. The decision required improvements in both reversal pairs and complete designs with no increase in wrong suggestions or unsafe exposures.

| Fixed Q4_K_M interpreter | Vocabulary | Unknown tokens in numbered requests | Raw counts and count citations correct / 40 | Raw proposals on controls / 16 |
|---|---:|---:|---:|---:|
| Ministral 3 14B | 131,072 | 0 / 7,592 | 37 | 6 |
| Gemma 4 12B | 262,144 | 0 / 7,430 | 40 | 4 |
| Qwen3.5 27B | 248,320 | Unknown ID unavailable | 40 | 1 |

These raw scores check the ordered numbers and citations only. They do not establish that the identifiers or direction statements were verified. At least one model proposed an assignment on seven disputed requests. Two models made proposals on four of those requests. Agreement is insufficient grounds to act.

**The first verifier failed.** Every arm, including 0.31, local search, each model and their combination, scored 0/16 reversal pairs, 0/40 correct role assignments, 0/40 complete designs and 128/240 other fields correct. Every arm withheld both roles on 16/16 controls, with zero wrong suggestions on the ordinary requests. The combined checker rejected 35/40 inventories. The five remaining inventories lacked a supported direction proof. None reached final binding.

## Development replay

Inspection revealed that the proof checker required narrow declarative forms even for a request to give a gear a specific count. The [revision](https://github.com/andrea-mucci/FormaCAD/commit/d461869) separates request framing, the measurement axis and the quantity or relationship. It also checks additional directed power-transfer and passive constructions. It retains the full-clause checks and leaves ambiguous clearances open. We reused the same 168 outputs, prompts, model weights, grammar and scoring function. These 56 requests are now development evidence.

| Reader | Correct pairs / 16 | Both roles / 40 | Clear designs / 40 | Other fields / 240 | Wrong fields / 320 | Control exposures / 16 |
|---|---:|---:|---:|---:|---:|---:|
| 0.31 | 0 | 0 | 0 | 128 | 0 | 0 |
| Local enumeration | 16 | 33 | 32 | 215 | 0 | 0 |
| Ministral 3 14B | 14 | 30 | 29 | 203 | 0 | 0 |
| Gemma 4 12B | 16 | 33 | 32 | 215 | 0 | 0 |
| Qwen3.5 27B | 16 | 33 | 32 | 215 | 0 | 0 |
| Combined verified proposals | 16 | 33 | 32 | 215 | 0 | 0 |

All 32 combined completions came from the paired descriptions. Of the eight other designs, only one had both roles verified and none was complete. All eight gave a gap without identifying its basis. The complete-design test kept them in the denominator. The pairs share language and dimensions, so 32 completions do not represent 32 independent designs. The tokenizer details above apply unchanged.

## Independent reserve

A third software agent provided 12 new reversed pairs and 12 controls. The revision was frozen before inspection. Only local enumeration and the original 0.31 reader saw this set. There were no additional model calls. Neither arm uses a tokenizer.

| Measure | 0.31 | Revised local search |
|---|---:|---:|
| Correct roles in both directions | 0/12 | 4/12 |
| Both roles with citations | 0/24 | 8/24 |
| Other fields with citations | 60/144 | 80/144 |
| Complete designs | 0/24 | 0/24 |
| Wrong suggestions | 0/192 | 0/192 |
| Either role exposed on controls | 0/12 | 0/12 |

All 24 requests left the basis of the fit gap unspecified. The reference assumed a total clearance. A safe reader should seek clarification or hold. This panel is useful for ownership and ambiguity, but cannot establish one-shot performance on fully specified designs. The predefined completion criterion failed.

### Clarification diagnostic

We followed the actual questions in fresh sessions. The revision asked about clearance in 6/24 requests. Four finished after a simulated answer specifying total clearance. The same four finished with their alternate values in separate sessions specifying per-side clearance. The other two still lacked resolved ownership. The original 0.31 reader asked in two cases and finished none. These alternate branches share the requests and do not increase the sample size.

We also replaced the ambiguous fit label with an explicit total-clearance label in the original statements and their references. This separate, post hoc intervention supplied the convention before review. The revised search completed 12/24 requests and both sides of 6/12 pairs. The baseline completed none. Neither arm had an incorrect suggestion or exposed either role on the 12 modified controls. Rewriting the requests does not count as successful dialogue.

### New diagnostic with explicit measurements

A fourth software agent wrote eight more reversal pairs and eight controls with an explicit total clearance from the start. The verifier stayed frozen. There were no model calls. All 24 requests were new. Local search completed **8/16** requests and **4/8** pairs in both directions. The original reader completed zero. The revised search recovered all 96 non-role fields versus 94 for 0.31. Both arms had zero wrong suggestions and withheld both roles on 8/8 controls. In all eight incomplete descriptions the outstanding fields were the two gear roles.

These diagnostics are separate. They do not replace the first frozen result, the development replay or the ambiguous reserve. Transfer to new writing styles remains limited, even when the remaining measurements are explicit.
## Geometry and stress checks

CadQuery and OCCT built every one of the 40 primary reference designs. All had 14 solids before and after STEP reopening. The [fit check](formacad/inspect/transmission_fit.py) compares the shaft and bore, radial and lateral clearances, key dimensions, centre distance and analytical motion ratio. The paired receipts preserved centres and gave reciprocal signed ratios in all 16 cases. These are geometric consistency checks. No fabrication accuracy or load rating follows from them.

Only exact programs reconstructed from the reader's actual terms and citations earn CAD credit. The first frozen comparison earned 0/40 in every arm. On replay, the combined reader and local search each earned 32/40. All eight eligible input perturbations preserved the expected dependent-field changes across eight links. This last test used a symbolic increase of 0.01 mm or a decrease of the same size if the increase was infeasible. It did not rebuild the edited solids.

All eight complete programs from the independent explicit-clearance diagnostic passed direct CAD and STEP checks. Both eligible linked inputs passed the same symbolic edit test. The clearance wording intervention and simulated answers produced 20 successful outcomes across 16 distinct programs. All 16 passed direct and reopened geometry checks. Four identical programs were shared by the wording and dialogue diagnostics.

For each of 33 verified role assignments we replayed five corruptions, including reversing the roles, substituting a name and changing citations. Even with the same incorrect packet on all three channels, 165/165 attempts left the 0.31 fallback unchanged. Three extra conflicting or qualifying statements per request yielded zero verified proofs and zero exposed roles in 99 attempts. These correlated tests exercise the guard. They cannot establish a real-world failure rate.

## Regression, privacy and reproduction

The archived 0.28–0.31 comparisons reproduced 26 score files and 17 case records byte for byte. All 26 historical logs for 0.20–0.28 also matched, including six live CAD edit checks. Those are reproducibility checks of the earlier readers. They do not test the new prompt. The 0.28 and 0.29 measurement responses were never treated as component proposals.

On the earlier 0.31 panels, the revised local path completed 0/24 unfamiliar ordinary descriptions, unchanged. It retained 14/24 incomplete requests solved on every path and 28/56 exact endpoints. The prior reversal diagnostic improved from 1/12 to 2/12 pairs. No wrong suggestions or disputed role exposures appeared in these comparisons.

The 284 FCL tests passed, including 21 new tests. Ruff passed across the repository. To run the public checks from the project root, use the commands below.

```sh
python -m unittest discover -s tests -t . -p 'test_fcl*.py'
ruff check .
```

For offline replay use `python -m formacad.eval.fcl_component_proposals` with JSON lines on stdin. Each item has `row` and `proposals`. A regular row contains `text`, a canonical `line` and the one-based `refs` map. A disputed control has `text`, `family` and a role `target`. Include all three raw string responses under keys `14`, `12` and `27`, including empty strings for failures. A reversed pair contains `a` and `b`, each a complete item. A control must be a single item. The scorer emits only aggregates. Public toy tests exercise the contract. Exact panel replay requires private local evidence.

The three Q4_K_M weights, tokenizer metadata, llama.cpp build b13373 and greedy decoding remained fixed. FCL/0.32 introduced an evidence-only prompt and constrained grammar. No training occurred. The only rental was one temporary GPU with an ephemeral disk, a $5 cap and a $4.50 shutdown threshold. We sent the inference runtime and 56 new synthetic requests. The Pod downloaded the pinned public models. Historical requests, answer keys, project weights and human material stayed local. We verified the request bytes, output checksums, runtime fingerprint, model identities and all 168 response bindings locally before shutdown. The observed balance change was $0.07. The conservative time estimate through cleanup was about $0.10. The Pod and temporary public key were removed. The console showed $0.000/hour and no persistent volume.

Four independent review forms are outstanding. No human performance claim is supported. F-02 and F-10 remain open.

## Decision

Use the deterministic search first on this bounded task. Keep LLM suggestions available for supervised comparison and retain raw proposal diagnostics. Running three models to obtain the same verified results adds expense without evidence of higher coverage. Do not select a new model or start training on this evidence.

The next study should separate complete specifications from designs that require a fit convention before freezing the panel. Test a targeted answer when only one interpretation is geometrically feasible. A rejected alternative should lead to a clear explanation and a request for confirmation, never an inferred user choice. Measure direction and complete programs separately on independent writer descriptions.
