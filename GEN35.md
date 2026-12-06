# FormaCAD Gen-35 · training and tool planning

[Geometry transformer study](GEOMETRY35.md) · [Execution and isolation](GEN34.md) · [Roadmap](ROADMAP34.md)

Gen-35 trains three separate components from scratch. A small policy selects CAD tools and copies plate dimensions. A multimodal transformer learns geometry and edits from a larger procedural pool. A separate private experiment learns planar regions from reviewed real meshes. Each has its own checkpoint, inputs and evaluation. Their parameter counts describe different models.

## Build an editable part

Use a Linux checkout with the Gen-34 runtimes. Use fresh directories for outputs. All examples here are procedural. Keep real requests, weights, geometry, source inventories, consent records and reports outside version control.

```sh
umask 077
py=.venv/bin/python
d=runs/demo35
mkdir -m 700 "$d"
cat > "$d/job.json" <<'JSON'
{
  "plate": {"x_span": 80, "length": 45, "thickness": 6, "bore_diameter": 14},
  "need": ["fcstd", "blend"]
}
JSON
"$py" -m cadbench.planner35 "$d/job.json" --fixed --output "$d/fixed"
```

Read plan.json in the output directory. Only use the directories listed in accepted. A missing trace or null acceptance withholds the entire bundle. For the example, inspect the FreeCAD and Blender files in their respective attempt directories. Both must pass inspection. The terminal action can also request clarification or stop for review. To answer a question, correct the input and run again in a fresh directory.

- Plate inputs are millimetres, centered on all axes, with an optional centered through-bore. Give exactly one name for each dimension. Accepted pairs are width/x_span, length/y_span, thickness/z_span and diameter/bore_diameter. Specify zero for solid stock. An optional draft uses the four canonical keys and may consume one attempt. Editable values must match exactly even if mesh tolerances pass.
- For an already reviewed mixed-feature graph, replace plate with native containing the Gen-34 request object. This route preserves the source graph, relations and edit probes. It uses the native FreeCAD and CadQuery workflow together, with the plate base at Z zero.
- Requested outputs are step, stl, fcstd, blend, scad, cq (CadQuery Python) and ocp (direct OCCT Python). The default is step. Native graphs support step, fcstd and cq. The planner cannot convert a complex graph to Blender or OpenSCAD.
- Optional available restricts the installed tools. Use cadquery, occt, freecad, openscad, blender and native. Native also requires freecad and cadquery. Detection is preliminary. Worker failures remove that route. Optional seconds overrides per-tool cost estimates. Defaults approximate local Gen-34 times, with a nominal native cost. They are hints.
- Use trusted reviewed inputs and checkpoints. No model-supplied shell commands run. The same isolated templates, inspection limits and runtime assumptions as Gen-34 apply. Approval checks the generated geometry and required artifacts. It does not certify manufacture, load capacity or printability.

## Reproduce the policy training

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -m cadbench.benchmark34 --train 4 --seed 34 --output "$d/plates"
"$py" -m cadbench.native_benchmark34 --jobs 2 --output "$d/regression"
"$py" -m cadbench.corpus35 --jobs 3 --output "$d/native"
"$py" -m cadbench.train35 --plates "$d/plates" --native "$d/native" --output "$d/models"
"$py" -m cadbench.planner35 "$d/job.json" --model "$d/models/35.pt" --output "$d/learned"
"$py" -m cadbench.benchmark35 --models "$d/models/35.pt" "$d/models/36.pt" "$d/models/37.pt" --jobs 3 --output "$d/benchmark"
"$py" -m cadbench.stress35 --models "$d/models/35.pt" "$d/models/36.pt" "$d/models/37.pt" --output "$d/stress.json"
```

The planner has 2,145 parameters. A shared 18→48→24→1 network ranks each tool and the ask, stop and accept actions. Inputs include request completeness, remaining coverage, capability matches, availability, estimated time, complementary tools, previous inspection status and remaining budget. A separate eight-key embedding learns four source pointers. It copies numbers exactly from shuffled named fields. The executor compares the result with the explicit request. Native arguments pass through unchanged. This version has no free-text planner or learned construction of arbitrary CAD graphs.

Training uses AdamW, a learning rate of 0.009, 45 epochs, batches of 256 and seeds 35, 36 and 37. The 256 shuffled pointer examples per seed reuse a closed vocabulary. An early pilot included only post-call observations from actual executions. The reported run also supervises the initial tool on those trajectories. Seed 35 was designated for live execution before scoring.

| Training source | Decisions | Meaning |
|---|---:|---|
| 6,000 simulated plate jobs | 11,723 | Fixed-policy imitation with sampled inspection outcomes, missing fields, availability and latency changes |
| 20 verified Gen-34 plate trajectories | 55 | 20 prescribed first tools and 35 post-call decisions, including rejected proposals |
| 42 new native trajectories | 84 | 42 prescribed native calls and 42 observed accept or stop decisions |
| Total | 11,862 | Multiple states can come from one design |

The training reader enumerates only the expected plate training cases and the training partition of the new corpus. It checks artifact hashes, negative error evidence and split membership. Model files record the training table digest. A separate groups.jsonl links row numbers and hashes to trajectories, designs and families. Keep whole groups together in future splits. Replaying the new regression traces reproduced the exact training table digest. The fixed baseline minimizes call count, then estimated total latency and initial latency. It also supplies simulation labels. Agreement measures imitation. Measured execution quality and cost remain separate criteria.

A hard capability check excludes impossible actions, including premature acceptance. Only a complete bundle can pass. One failure can trigger a different available backend or restoration of explicit draft dimensions. The two-call limit includes simulated outages. The neural policy may stop early. Question wording, validators, repair values and limits are deterministic. Keep the fixed route available.

## Data creation and evaluation

Eight procedural construction families combine mirrored features, slots, pockets, counterbores, countersinks, tilted bores, bosses and edge finishes. Linked width and gauge edits exercise placement and dependent sizes. Two matched controls per family introduce a cyclic relation or an invalid edit. A negative must fail with the expected compiler error. An unavailable worker cannot count as a successful rejection.

| Native split | Families | Valid graphs | Verified states | Expected rejections |
|---|---:|---:|---:|---:|
| Training | 6 | 30 | 90 | 12 |
| Held out | 2 | 10 | 30 | 4 |

All 56 outcomes matched, with 280 artifact hashes checked. Family separation covers combinations of operations. Individual operations and dimension ranges overlap. The native tests measure dispatch and execution on supplied graphs. The ranker does not see their individual features.

The Gen-34 regression rerun passed all 15 clean cases, detected and restored all 15 injected errors and passed all 90 states of the 18 older fixtures.

On 1,200 simulated thin-plate jobs, the three learned policies agreed with the fixed first choice on 1,199, 1,200 and 1,200 requests before masking. One mask correction brought all three to full agreement. Each covered 712 feasible jobs, requested 110 necessary clarifications, stopped on 378 infeasible jobs and copied all 1,090 complete argument sets. These are development simulations with assumed successful execution and familiar field names. The pilot also used this suite.

The separate stress test enumerates all 32 subsets of the five plate tools and all 63 bundles of one to three supported formats. It checks feasibility by independent subset enumeration. All three policies and the baseline covered all 631 feasible combinations at minimum call count and estimated cost, and stopped on the other 1,385. With the first selected tool disabled after selection, 58 remained feasible within budget. All 58 recovered. This simulation uses one plate and default costs.

| Live metric | Fixed | Learned, seed 35 |
|---|---:|---:|
| Correct outcomes including questions and stops | 29/29 | 29/29 |
| Valid initial decision before masking | 29/29 | 29/29 |
| Complete verified output bundles | 20/20 | 20/20 |
| Held-out native states verified | 30/30 | 30/30 |
| Necessary questions / unnecessary questions | 2 / 0 | 2 / 0 |
| Correct stops | 7 | 7 |
| CAD calls plus simulated outages | 27 + 2 | 27 + 2 |
| Median elapsed seconds per task | 9.77 | 9.18 |
| Sum of individual task seconds | 240.54 | 241.04 |

These are 15 plate scenarios on one design and 14 native graph cases. A separate replay verified all 58 plans and 214 artifact hashes. The runner checks hashes, replays both workflows and distinguishes intentional native errors from infrastructure failures. A call counts one adapter attempt, including its internal build and inspection processes. Tasks ran interleaved with three workers and other local jobs. The timing difference does not establish a speed advantage. The learned policy matched a small deterministic search on this contract. Keep fixed routing as the reference.

In the [separate transformer experiment](GEOMETRY35.md), increasing the training pool improved exact channel counts on fresh shapes but increased wrong edits across the two seeds. Doubling the update count as well raised fresh mean overlap to 73.93% while the wrong-edit count remained elevated. Keep the earlier reference checkpoints while expanding language coverage and measuring edit reliability.

## Growing the real dataset

Keep license groups, human authorship, procedural examples and evaluation material separate. Use [reviewed Git intake](INTAKE32.md) with pinned evidence and all prior bounded indexes. Use the Gen-33 pairing pipeline for oriented samples, depth and section observations. Recheck overlap against protected creators and source geometry. Keep candidate native documents separate until their histories rebuild and linked edits pass independently.

The optional private segmentation study trains a fresh 2,401-parameter point classifier on a separate reviewed CC BY-SA 4.0 collection. It replays the training intake and protected Commons releases before fitting. It compares a learned classifier and a threshold control on clean and perturbed samples. Labels approximate connected planar mesh regions. This retrospective experiment provides evidence about surface classification. A separate test is needed for editable reconstruction. Reuse requires your own local releases, original review evidence and ordered history. Repeat the evaluation argument for each protected release.

```sh
mapfile -t history < "$HISTORY_FILE"
"$py" -m cadbench.segment35 --train "$TRAIN" --evidence "$EVIDENCE" --policy "$POLICY" \
  --history "${history[@]}" --evaluation "$EVAL" "$REVIEWS" --output "$d/segmentation"
```

Keep real measurements, attribution, private reviews, derived training pairs, checkpoints and all generated files local. Only synthetic aggregate results are included here.

## Next experiments

Collect competing successful and failed trajectories on the same complex requests. Measure real cost and quality before learning preferences. Add independent human phrasing, missing references and corrected follow-ups with consent. Train localized edits and placement references against verified native histories. Preserve locked dimensions and compare against fixed repair on fresh creators. Expand geometry coverage and evaluate supported and unsupported topology separately before scaling the shared model.
