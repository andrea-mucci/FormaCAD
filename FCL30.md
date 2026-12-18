# FCL/0.30 · Who drives, and what does the clearance mean?

**Keep the new worksheet opt-in.** On a fresh reserve, the revised reader completed **8/16** transmissions versus **5/16** for 0.29. It retained all five baseline successes. It resolved both questions for every possible answer in **3/8** ambiguous requests. Five still stalled. These are small synthetic tests of local interpretation rules. FCL/0.20 remains the supervised default.

The first version failed its acceptance test. It completed **0/48** designs on two earlier panels. The revised reader reached **18/48** after seeing those failures. Only the separate reserve tests that revision on new requests.

[Offline example](FCL.md#review-a-transmission-in-fcl030) · [Component evidence](formacad/fcl/transmission.py) · [Session](formacad/fcl/conversation.py) · [Paired evaluation](formacad/eval/fcl_conversation.py) · [Fit inspection](formacad/inspect/transmission_fit.py)

## What changed

- Each assignment ties a field to its component, quantity, unit, source sentence, expression and measurement convention. A literal on just the input shaft cannot establish both shaft diameters. Separately stated member dimensions must agree, with both citations retained.
- Gear labels and power flow determine ownership. Reversing the driver changes the signed speed ratio even when centre distance is unchanged. An unordered pair has two candidate assignments. The host cannot select one from size, geometric feasibility or a model vote.
- The CAD graph uses the total difference across the bore diameter and across the keyway width. An explicit per-side value doubles once, after exact unit conversion. A missing convention withholds the gap and dependent suggestions. A link needs its own source. A total qualifier on backlash cannot supply the convention for clearance.
- The session checks all candidate graphs and nominal constraints before offering a choice. With two open choices, it asks for the driver first and fit basis second. Each step has its own token and revision. An invalid reply consumes the token. Each answer reruns the graph, preserves original citations and records the confirmation separately. No action is approved.

The reader supports a finite English grammar. It can leave valid language unresolved. A question requires enough evidence for the rest of the graph and every offered alternative. When only one option falls inside the design envelope, the reader still requires the reviewer to restate the measurement.

## Study design

Three software agents independently wrote 120 synthetic requests across three panels. No complete request text matched the 2,276 earlier synthetic requests. Wording patterns may recur. The new comparison uses **rules only** on both arms. No model tokenizer applies. We separately replayed existing interpreter outputs on older requests.

An ordinary success requires the right family, every field, the exact directed expressions, all one-based sentence citations and no open question or unresolved text. A literal matching today's evaluated value fails a symbolic link. A wrong family invalidates its suggestions. A control measures exposure of the named disputed field only. All attempts remain in the denominator, including failed reviews.

A dual request leaves two counts unordered and the fit convention unstated. A valid first question must withhold both counts, the gap and its dependents, identify the input gear, cite the pair and offer the two assignments. The second question must preserve the chosen assignment, cite the fit and offer both exact conversions. The scorer runs each path in a fresh session. Both orders and both bases must finish with exact, clear graphs. Unasked questions lose their reply opportunities. These are simulated answers.

The initial criterion required a paired net gain in complete designs and in fully solved dual requests without more wrong fields, disputed exposures or premature choices. After the failure we used the same criterion on a separate, smaller reserve. None of the panels authorizes automatic editing.

## First test and inspected replay

The [initial reader and scorer](https://github.com/andrea-mucci/FormaCAD/commit/cc1084b) preceded inspection of 44 prose and 44 shop-note requests. Each panel contained 24 ordinary requests, 12 controls and eight dual requests. Compare within each row.

| Main synthetic panels | 0.29 | Frozen 0.30 | Revised 0.30 after inspection |
|---|---:|---:|---:|
| Complete prose | 0/24 | 0/24 | 5/24 |
| Complete shop notes | 0/24 | 0/24 | 13/24 |
| **Complete overall** | **0/48** | **0/48** | **18/48** |
| Correct family | 23/48 | 23/48 | 48/48 |
| Correct literals | 76/325 | 77/325 | 248/325 |
| Correct links | 10/59 | 12/59 | 43/59 |
| All links in a linked design | 4/31 | 6/31 | 20/31 |
| Chains including the input | 2/8 | 2/8 | 7/8 |
| Wrong ordinary suggestions | 9/384 | 9/384 | 0/384 |
| Disputed target exposed | 1/24 | 1/24 | 0/24 |
| Initial counts or fit guessed | 0/16 | 0/16 | 0/16 |
| Exact dual paths | 0/64 | 0/64 | 44/64 |
| All four paths correct | 0/16 | 0/16 | 11/16 |

Both original readers failed to return a first view on 20 ordinary requests, nine controls and four dual requests. Five other ordinary requests were classified as plain gear pairs. The shared routing problem hid much of the possible improvement. The control failure involved a key height interpreted as width.

The [revision](https://github.com/andrea-mucci/FormaCAD/commit/18c7b72) recognizes a keyed transmission from co-occurring tooth, module, shaft, key and fit or mesh requirements. A previously different or unavailable interpreter schema supplies no citations to this route. The revision also checks active and passive drive direction, shared fit locations, measurement axes and lists of assignments. It returned all 88 first views. These results include development on the inspected requests.

## Unseen reserve after revision

The revised reader was frozen before inspecting these 32 additional requests. Both readers returned every first view.

| Reserve | 0.29 rules | Revised 0.30 rules |
|---|---:|---:|
| **Clear complete transmissions** | **5/16** | **8/16** |
| Correct literals | 80/106 | 90/106 |
| Correct directed links | 16/22 | 19/22 |
| All links in a linked design | 7/10 | 8/10 |
| Chains including input | 1/3 | 3/3 |
| Wrong ordinary suggestions | 0/128 | 0/128 |
| Disputed measurements exposed | 0/8 | 0/8 |
| Premature gear assignments | 0/8 | 0/8 |
| Premature fit or dependent suggestions | 0/8 | 0/8 |
| Targeted ownership questions | 1/8 | 3/8 |
| Correct ownership outcomes | 2/16 | 6/16 |
| Targeted second questions | 0/16 | 6/16 |
| Exact answer paths | 0/32 | 12/32 |
| **All four paths correct** | **0/8** | **3/8** |

Five designs passed both readers, three improved, zero regressed and eight failed both. The reserve met the paired criterion, with only three differing outcomes. A two-sided exact sign test gives p = 0.25. The small gain needs replication. Four incomplete transmissions lacked confirmed tooth assignments. Three were missing the shaft diameter and three the face width. These groups overlap. Unresolved upstream requirements prevented five dual requests from reaching a usable first question.

## Geometry and edit checks

CadQuery and OCCT independently built all 48 original and 16 reserve reference programs. Each had 14 solids directly and after STEP reopening. Only exact, clear matches receive ordinary CAD credit. The revised reader earned 18/48 on inspected replay and 8/16 on the reserve. The 0.29 baseline earned 0/48 and 5/16 respectively.

For an additional check we built the actual 12 successful reserve reply outcomes. All 12 retained 14 solids before and after STEP. The [fit diagnostic](formacad/inspect/transmission_fit.py) checks both stacks against the resolved graph. It verifies the bore minus shaft diameter, radial distances, lateral key clearance, key size, key length and centre distance. Its numerical agreement threshold of 0.00001 mm is a kernel consistency check. It says nothing about language accuracy or manufacturing tolerance. The signed ratio is checked against the analytic motion record.

An initial diagnostic incorrectly compared the kernel's `key_side_mm` with key width. The kernel measures one side's clearance. We corrected the check to compare twice that clearance with the total fit and infer square key width from key volume and length. All receipts were rechecked without changing the frozen scoring rules or rebuilding the outcomes.

For each eligible independent length, we tried a +0.01 mm change and then −0.01 mm if needed. The symbolic graph had to preserve the affected fields, expressions and predicted slopes. On exact reserve designs 7/7 changes passed across eight dependent links. On the 12 answer outcomes 20/20 passed across 20 links. These perturbations test the graph. They do not rebuild each edited solid.

## Historical replay with fixed models

Both versions used the same saved responses from Qwen3.5 27B (vocabulary 248,320, unknown rate unreported), Gemma 4 12B (262,144, 0% unknown tokens) and Ministral 3 14B (131,072, 0% unknown tokens). The earlier Q4_K_M weights, prompt, constrained grammar and payloads are unchanged. Response checksums and payload bindings were reverified locally. The model-assisted rows below reuse 288 responses to the 96 original 0.29 requests and 216 responses to 72 original 0.28 requests. The local rules rows use no tokenizer.

| Complete and clear designs | 0.29 | Initial 0.30 | Revised 0.30 |
|---|---:|---:|---:|
| 0.29 main with stored responses | 36/60 | 34/60 | 37/60 |
| 0.29 main with local rules | 35/60 | 33/60 | 36/60 |
| 0.29 reserve with local rules | 5/20 | 7/20 | 11/20 |
| 0.28 with stored responses | 31/48 | 30/48 | 31/48 |
| 0.28 with local rules | 21/48 | 20/48 | 21/48 |

On the model-assisted 0.29 comparison the revised reader retained 34 successes, gained three and lost two. It completed 24/44 transmissions, 9/10 gear pairs and 4/6 spindles. It recovered 59/71 links versus 55/71, but 336/387 literals versus 343/387. It asked four targeted ownership questions versus six. Both orders completed after a single reply in 2/12 cases for each reader. Older requests provide no answer key for a second fit question, so no additional answer was assumed. The reserve replay gained seven designs and lost one. Both readers withheld every labelled disputed target on the older panels.

The historical suite also reran the supervised checks, including the 0.20 archive and six live edit probes, through the 0.28 replay. Earlier test sets are regression evidence only. All 230 FCL tests and repository Ruff checks passed. We did not run unrelated training or historical model tests.

## Decision and limits

Keep the three interpreters fixed. The reserve improvement supports retaining the component and fit checks in supervised research. It does not establish language generalization. The original 0.29 replay gained only one complete design overall. The first 0.30 test exposed a brittle family selector. The new rules still struggle to establish gear roles and shared dimensions in prose.

Next, prioritize questions that can safely resolve one component while another independent requirement remains open. Preserve the unresolved branch and test the original regressions alongside a new blind panel. Require a larger prospective comparison and independent writers before changing the default.

Four independent forms from the earlier study remain outstanding. Its sealed reader and scoring protocol are unchanged. No human benchmark or model-assisted result on the new panels is claimed. No training, new inference, cloud expenditure or private uploads occurred. Request texts, responses, geometry receipts, study hashes and the interactive casebook stay local. Public artifacts contain implementation, toy tests and aggregates.
