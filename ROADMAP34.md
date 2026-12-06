# FormaCAD engineering roadmap

The goal is a model trained from scratch that can interpret a request, maintain an editable design, choose engineering tools, inspect their outputs, repair a proposal and ask for missing information. The user should receive dimensions, relationships, editable source, test evidence and unresolved assumptions alongside the shape.

## Architecture

1. Encode conversation, units and references alongside registered images, depth, point normals and optional section observations. Record which measurements were actually available. Preserve an explicit coordinate frame and physical scale.
2. Use a shared dense transformer with cross-attention between language, geometric tokens and the current operation graph. Decode typed operations with references to prior features, sketches and constraints. Copy exact numeric values from evidence when possible. Retain units, uncertainty and provenance.
3. Maintain a versioned design state. Each tool call consumes a snapshot and creates a candidate. Keep previous versions for edits, comparisons and undo. Resolve missing dimensions, inconsistent constraints and topology conflicts before promotion.
4. Let the model choose from a capability registry. Compile checked arguments into trusted Python or CAD templates. Run tools out of process. Return structured observations including failures, timings and artifact hashes. Enforce budgets outside the model.
5. Train on complete trajectories. Separate pre-call prediction, post-inspection decisions and verified repair targets. Keep later observations out of earlier inputs. Evaluate the final artifact independently of model confidence.

These are engineering targets. [Gen-34](GEN34.md) implements the first execution and feedback paths. [Gen-35](GEN35.md) adds a trained action ranker, verified procedural trajectories and separate geometry training studies. [Gen-36](GEN36.md) adds recovery from aligned measurements, revision history, locked dimensions and a separate channel editing study. [Gen-37](GEN37.md) updates shared attention for channel editing and reconstruction. [Gen-38](GEN38.md) connects real-mesh occupancy training to the fluted recipe and language model. The execution planner remains separate. [Gen-39](GEN39.md) adds adaptive refinement, registered opening checks and a controlled study of shared section features. Structural screening remains scheduled for a later milestone.

## Training commitments for each milestone

Pair tool development with new data, actual fitting and evaluation. Record how many unique designs, creators, human instructions, derived observations and decision steps were added. Report which examples entered each checkpoint and which remain quarantined or reserved for evaluation. Preserve a matched baseline and test on fresh families before promoting a model. Publish code and synthetic aggregates only. Keep private data, provenance, real measurements and weights local.

## Milestones and release criteria

| Stage | Development priority | Evidence required before promotion |
|---|---|---|
| 34 | Isolated FreeCAD, CadQuery, direct OCCT, Blender and OpenSCAD execution, editable outputs, inspection, bounded retries, private traces and tunnel review | Reopen artifacts, test native edits, inject errors, replay complex requests, verify isolation and record abstentions |
| 35 | Learn tool and argument selection, including clarification and stop actions. Expand mixed-feature, curved and failed examples. Add export capability, editability, latency and availability to the decision input | Compare with fixed routing on unseen design families and missing-tool tests. Report valid first choice, complete task success, unnecessary questions, time and calls |
| 36 | Learn localized repairs and conversational edits. Predict sketch constraints, advanced attachment planes, rotations, reference frames, patterns and cross-feature dependencies. Retain locked dimensions | Compare with one-shot generation and deterministic repair at equal budgets. Check solver status, changed and untouched regions, topology, rebuilds and undo |
| 37 | Integrate organic geometry. Combine Blender views and meshes with adaptive fields, splines, lofts, sweeps and editable CAD subparts. Learn sections from partial observations | Hold out creators and shape families. Separate original views, extra measurements and full-mesh conversion. Measure surface distance, volume IoU, openings, components, coverage and edit success |
| 38 | Expand screened training data, share spatial attention with editable reconstruction and test topology preservation | Compare matched losses, extra views, direct measurements, retained tasks and verified STEP coverage |
| Pending | Add Gmsh meshing and CalculiX structural screening with explicit loads, constraints, materials and units | Reproduce analytic cases and mesh convergence. Ask for missing boundary conditions. Report assumptions, sensitivity and failure modes |
| 39 | Expand licensed data, refine uncertain regions and train shared section features | Compare interpolation, surface fidelity, topology, reopened STEP coverage and a trained disconnected editor |
| Pending | Add PrusaSlicer and OrcaSlicer dry runs, printer profiles, orientation, supports, wall checks and material estimates | Validate layer coverage and settings against known profiles. Compare estimates with measured prints before relying on them. Keep physical printing under user control |
| 40 | [Scale the shared editor and protect observed openings](GEN40.md) | Compare matched compact and large training, test independent designs and verify conversion through reopened STEP |
| 41 | [Recover editable geometry and train against physical measurements](GEN41.md) | Verify unseen edits, inspect reopened solids against individual limits and compare learned correction with direct prediction and numerical fitting |
| Pending | Unify planning, generation, tool feedback, repair and conversation. Evaluate the [speculative scaling scenarios](SCALING39.md) through 100M toward 70B+, with an optional later sparse trillion-parameter experiment | Beat smaller baselines on protected tasks at matched budgets across multiple seeds. Report quality, cost, memory, latency and calibration |

Advanced placement prediction is a required model capability. Structured input remains available for exact placements. Test plane attachment, local versus global transforms, axis direction and dependent edits on unseen assemblies.

## Data and evaluation

- Keep consented human writing, corrections, private CAD, source inventories, traces, generated files and weights local. Separate human, procedural and model-produced examples. Preserve consent, author groups and revocation records.
- Expand reviewed sources across Printables, GrabCAD, Thingi10K and open repositories. Check each item's license, access terms, attribution and permitted uses before ingestion. Account access alone grants no additional reuse rights. Quarantine unclear rights and separate incompatible licenses.
- Prefer native histories and paired edits where available. Treat inferred construction histories as hypotheses. Mesh-only objects can supervise shape, views and print checks. Include organic shells, curved supports, branching forms, decorative objects, mixed assemblies and thin walls.
- Freeze evaluation before training. Group by creator, upstream project, remixes, near duplicates and procedural family. Keep all views, backend variants and edits of one object together. Rotate previously inspected cohorts into development. Include unseen human authors and multi-turn paraphrases.
- Score every attempted task, including failures and abstentions. Report conditional quality and coverage together. A high overlap can hide a missing tunnel. Test local clearances, topology, constraint satisfaction, STEP round trips and edit propagation separately. Test tolerance to noise, registration errors and missing views.
- Prefer supervised imitation on verified actions first. Add hard negatives and paired ranking when competing executions have reliable labels. Consider bounded outcome-based optimization only after independent validators resist shortcuts. Never reward success based solely on process exit or generated explanations.

## Compute and tooling

Use CPU workers for CAD kernels, mesh validation and slicing. Keep the CPU virtual environment as the reproducibility baseline. Use the separate CUDA environment for batched transformer training. The Gen-30 and Gen-31 joint trainers accept an explicit CUDA device and retain CPU defaults. Profile end-to-end time including geometry, transfers and validation.

Start with the compact dense models. Compare exact dimension copying, constrained decoding, retrieval from approved local examples, modality dropout and cross-attention individually. Test mixed precision against FP32 before enabling it for training. Keep geometric validation at kernel precision. Defer mixture of experts until specialization, routing balance and measured throughput justify the complexity. Keep deterministic tool checks at every scale.

Use local storage for private artifacts, with the additional disk available for large caches. Record seeds, environment versions, split manifests and checkpoint hashes. Estimate accelerator hours from measured throughput before renting hardware. Cloud work requires an approved budget and data scope. Terminate temporary resources after use.

The immediate priority is diverse, independently verified execution data. Five tools performing the same small task provide parity tests but weak supervision for deciding which tool is best.

## After Gen-42

[Gen-42](GEN42.md) connects rendered geometry feedback to the shared editor and checks channel connections after rebuilding. The next precision experiments should separate sensor noise, tessellation bias and registration error. Measure which additional datum most reduces error, then ask for it explicitly. Calibrate the decision to hold a draft on a separate cohort with independently measured sections. Include changing floor depths, nonuniform openings and out-of-family parts.

Collect reviewed native histories with known units, attachment frames, edited states and measured reference geometry across independent creators. Keep mesh section supervision separate from verified dimensions. Repeat the direct and feedback controls at matched compute before increasing transformer width. Track incorrect edits, unrequested changes and review coverage alongside overlap.
