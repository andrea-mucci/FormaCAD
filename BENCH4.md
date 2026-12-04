# Gen-4 comparison and clarification probes

The [runner](cadbench/bench4.py) compares Gen-3 hybrid with Gen-4 on identical prompts. The [summary](results/gen4/summary.json) gives suite and subgroup counts. The [individual records](results/gen4/scores.jsonl) include compact proposals, candidate geometry, the selected interpretation, clarification choices, reference targets and outcomes. No answer, target or geometry reference is supplied to inference.

## What changed during evaluation

The first Gen-4 pass exposed a failure mode. A valid solid could contradict explicit words in an impossible request. For example, a decoder could move a center-referenced hole to an edge reference to keep it inside the plate. The [original results](results/gen4/pre-guard.json) preserve totals, all case outcomes and complete placement probe records. The digest in that compact report identifies the original full score file, which can be regenerated with the pre-guard command. The correction checks candidates against explicit textual evidence. The original placement probes are now development cases. Their improved scores measure regression recovery.

The [fresh comparison](results/gen4/fresh.json) uses a second set of 24 prompts frozen by the evaluation author before seeing the corrected inference or its predictions. It has six paired ambiguity tasks, twelve explicit versions and six invalid controls. It uses new layouts, including slots, multiple bosses, changed numeric choices and compound instructions. The same AI author knew the failure categories from the first comparison. This is a small follow-up with related vocabulary and repeated layouts. It is independent of tuning on these exact prompts, but it is not a human study. The report labels the original system `pre_guard` and the system after the first correction as `gen4`. This frozen comparison predates the later counterbore check.

| Fresh tasks | Gen-3 | Original Gen-4 | Gen-4 before counterbore fix |
|---|---:|---:|---:|
| Required two-way clarification | 0/6 | 6/6 | 6/6 |
| Explicit answers, including edits | 12/12 | 12/12 | 12/12 |
| Invalid requests rejected | 1/6 | 1/6 | 5/6 |

**A wrong counterbore was returned without a question.** The fresh invalid request specified a 14 mm through opening and a 9 mm mouth. At the time of the frozen follow-up, the proposal silently reversed these dimensions, making a plausible but unintended solid. Review size roles as well as placements. This failure remains in the frozen follow-up score. The subsequent [counterbore check](results/gen4/bore.json) addresses that known case. Its rerun is development evidence. The fresh comparison command disables that later check to preserve the original measurement.

The six ambiguous follow-ups include a slot missing its direction, competing numerical values, an unspecified supporting boss, alternative edge references and a second slot direction choice. Every corrected answer pair was offered as distinct selectable graphs. None of the twelve explicit answers required a structured follow-up. The checks evaluate the offered choices. User interaction with the review interface remains unmeasured.

## Fixed comparison

The last two columns describe corrected Gen-4. “Asked” counts structured questions. For explicit design tasks, the first choice is scored without an answer.

| Evaluation | Gen-3 | Original Gen-4 | Corrected Gen-4 | Returned wrong | Asked |
|---|---:|---:|---:|---:|---:|
| Historical | 685/696 | 686/696 | 687/696 | 5 | 173 |
| Earlier language | 212/240 | 211/240 | 211/240 | 0 | 0 |
| Operation pairs | 31/32 | 31/32 | 31/32 | 1 | 5 |
| Sharing instructions | 20/32 | 20/32 | 20/32 | 0 | 0 |
| Invalid requests rejected | 10/10 | 10/10 | 10/10 | 0 | 0 |
| Single-source | 32/32 | 32/32 | 32/32 | 0 | 0 |
| Paired challenge controls | 8/8 | 8/8 | 8/8 | 0 | 0 |
| Joined | 5/8 | 7/8 | 7/8 | 0 | 0 |
| Conversational | 5/8 | 6/8 | 6/8 | 0 | 0 |
| Mixed | 4/8 | 5/8 | 5/8 | 0 | 0 |
| Paired invalid requests rejected | 8/8 | 8/8 | 8/8 | 0 | 0 |
| Multi-source | 24/24 | 24/24 | 24/24 | 0 | 0 |
| Upstream | 6/7 | 7/7 | 7/7 | 0 | 1 |
| Development questions | 0/4 | 2/4 | 4/4 | 0 | 4 |
| Development explicit answers | 8/8 | 8/8 | 8/8 | 0 | 0 |
| Development invalid requests rejected | 0/4 | 0/4 | 4/4 | 0 | 0 |

The historical comparison gained two cases with no losses relative to Gen-3. Of 173 questions, 171 had the right provisional choice. In the two remaining cases a correct alternative was available. Four historical requests were rejected. Five returned an incorrect default, including three without structured clarification. Upstream, all fourteen edited states matched, but Ex016 still asks which reflection was intended. The earlier language suite lost one previously correct interpretation of “the boss that sticks out the least”.

**Geometry ranking did not change any returned default in the 1,129-prompt comparison.** These runs demonstrate gains from the combined pipeline. They provide no measured accuracy gain attributable specifically to final solid filtering or edit reranking. The controlled experiment below isolates those mechanisms. Earlier parser stages can already reject geometrically inconsistent graphs before this final check.

## Reading the scores

For designs, `pass` measures the default proposal against all required checks. A provisional pass with a pending clarification still needs a user decision. It does not measure completed interactive sessions. `clarified` counts proposals carrying a structured clarification. `question_pass` counts these among passes. Generic review reminders and rejection explanations are excluded. `wrong` counts returned failures. A rejection fails a valid request but passes an invalid control. `gained` and `lost` compare the same case to Gen-3. Never add the paired groups to their parent totals.

`distinct` counts distinct candidates reported before geometry selection. `multiple` counts prompts where more than one was considered. `invalid` counts failed nominal checks, and `geometry_changed` counts changes in the selected interpretation after validation. `changed_pass` counts correct proposals on those changed cases. It cannot by itself establish a causal benefit. These diagnostics are limited to selection records returned by inference. `alternative_recovery` counts failed default designs for which at least one offered candidate passed. This is an upper bound on possible gains from choosing among those candidates. No alternate answer receives credit in the default score.

## Reference suites

* The 1,042 earlier requests retain the [original comparison protocol](BENCH2.md). The 696 historical cases use their family-specific edited-solid criteria. Language tasks test dependencies and geometry. Operation pairs transfer edits by measurement order. The ten invalid prompts require rejection.
* The [Gen-3 challenge](BLIND3.md) retains the original 40 prompts for eight layouts. The 24 controlled multi-source cases require the exact editable graph previously checked over 144 states.
* All seven [upstream examples](TRANSFER2.md) use the same prompts and pinned originals. For both parsers the runner reimports the sources, verifies reference construction and tests three states per design. The filleted example remains in the denominator.
* The [new placement probes](cadbench/bench4_cases.py) were independently AI-authored and frozen by digest before examining Gen-4 inference. Four ambiguous requests explicitly name two possible anchors. Each has two corresponding precise descriptions, giving eight explicit tasks. Four additional controls request invalid geometry under the supported plate rules. These are diagnostic cases. They cannot estimate real user clarification rates.

A placement question passes only if the proposal requires an answer and exposes distinct labelled choices with both exact reference graphs and ordered measurement bindings. The two alternatives are checked to yield different nominal solids. Each reference is independently rebuilt at nominal size and after changing width, depth and diameter. Explicit requests require matching graphs, bindings and all four solids. This deliberately strict check does not judge the fluency of the question or whether a human would understand each label. A bare rejection of an ambiguous request is recorded but fails the actionable-choice task.

## Controlled geometry selection

The [injection experiment](results/gen4/control.json) supplies pairs directly to the selector in both orders. It bypasses text inference. A hole outside the plate is removed in both orders. In the second pair two holes are initially valid. One interpretation measures their positions from different references. Widening the plate by 1% then makes those holes overlap. The surviving interpretation with a successful edit ranks first, but the system still asks because both were valid initially. In the remaining pairs both candidates survive. One pair shares its original solid and diverges after widening. Another differs even at nominal size. Both retain the initial order and request clarification.

Geometry changes first choice in two of the eight deliberately constructed trials. This demonstrates the selection mechanism under controlled conditions and cannot estimate real-world gains.

## Evidence reuse

The runner pins Gen-3 evidence by SHA-256, verifies case identities and compares baseline decisions again. `reused` marks Gen-4 default requests identical to a previously scored Gen-3 proposal for that same case, including the ordered binding names needed to transfer edits. Newly interpreted requests use the original suite scorer. Within a case, identical candidates share a check. The linear suite always compares exact graphs to verified references. Transfer and new placement geometry are checked afresh. For the corrected pass, the runner can additionally reuse a locally measured original Gen-4 score when every case field, the graph and ordered binding names match. Alternate candidates reuse only a matching pass flag. A run without this cache performs the same checks directly. The kernels share OCCT. Passing a benchmark does not certify manufacturability.

## Reproduce

Run from the repository root with the project environment and fresh output names.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
mkdir -p runs
"$py" -m cadbench.bench4_control runs/control.json
"$py" -m cadbench.bench4_fresh runs/fresh.json
"$py" -m cadbench.bench4 --pre-guard --sources path/to/originals --output runs/original4 --jobs 4
"$py" -m cadbench.bench4 --verify --output results/gen4 --jobs 4
"$py" -m cadbench.bench4 --sources path/to/originals --output runs/comparison4 --jobs 4
```

Verification regenerates decisions, checks the saved evidence digest and recomputes totals. It does not need external CAD originals. Fresh scoring needs the seven [pinned files](cadbench/transfer2_sources.json) in a flat directory. To split a long run, generate baseline decisions with `--make-baseline runs/gen3-decisions.jsonl` and pass that file to the new comparison with `--baseline runs/gen3-decisions.jsonl`. Use this optimization only with locally regenerated evidence. The optional `--reuse-dir` expects trusted locally measured full score rows as individual files named by zero-based case index, such as `0.json`. It is unnecessary for ordinary reproduction. A partial run can resume from its output directory with unchanged code, inputs, weights and options.
