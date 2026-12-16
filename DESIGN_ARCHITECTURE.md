# FormaCAD design goals and acceptance tests

**Target architecture · proposed, unimplemented as a unified system**

A person should be able to describe an object, answer questions about missing requirements, inspect an editable design and ask for changes. A drawing, an existing part, a scan or an assembly can provide additional constraints. The system must also work from text alone. Complex industrial shapes, interacting parts and ornamental geometry are all required capabilities.

## Where the current system stops

[Gen-74](GEN74.md) compares whole words with [overlapping character sequences](formacad/models/subwords.py) on the same synthetic release. The v7 model combines learned pieces into one vector per word so the positions used for quantities and supporting phrases stay fixed. Its measurement reviewer still checks whole words. Both matched arms omit the Gen-73 quantity loss. The compiler, legal programs, assembly checks and separate depth model are unchanged.

[Gen-73](GEN73.md) holds the Gen-71 encoder, vocabulary, optimizer schedule and training size fixed. It replaces 48,000 synthetic requests with groups of six descriptions of one drawing. The main arm adds a loss on the existing role logits for active, superseded and withdrawn numbers. A matched control omits that term. The [reviewer](formacad/inspect/design_measurements.py) checks one explicitly labelled replacement against each model’s actual number assignments. A targeted withdrawal question may come from this reviewer. The source trace accompanies the model decision. Neither the 15 legal programs nor the separate scan encoder changed.

[Gen-72](GEN72.md) retains the v6 encoder and 15 programs. Training pairs a still-valid measurement with a withdrawal and pairs a replacement with an incompatible second value. The role target for a superseded number is `ignore`. Question labels cover the whole request. Three seeds repeat with and without phrase supervision. The [diagnostic](scripts/check_vetoes.py) can omit the insertion and fit checks independently. The normal design command uses both. Separate [STEP checks](scripts/check_shaft_revisions.py) measure whether a supplied parametric edit changes the expected components.

[Gen-71](GEN71.md) adds two token scores per field for the start and end of its supporting phrase. The encoder learns these boundaries on 48,000 complete descriptions of shafts and planters. It still predicts graph roles separately. The [shaft review sheet](TEXT_DESIGN.md#inspect-the-phrases-behind-a-shaft-request) compares the selected words and numbers across three models, after the usual decision. The evidence head neither changes that decision nor explains how the encoder arrived at it. Insufficient evidence leaves the draft subject to the same manual review. The experiment keeps the 15 legal programs, the Gen-70 reviewer and the separate scan system.

[Gen-70](GEN70.md) keeps the Gen-69 network and expands the synthetic training set to 420,000 requests. Its separate reviewer checks which length belongs to the housing and which describes the inserted part of each bushing. It also checks for some unsupported feature locations and additional components. It can withhold an entire graph. It cannot change a predicted number, supply a missing dimension or infer arbitrary relationships. Two experiments swap just the reviewer while keeping the checkpoint, vocabulary and decision threshold fixed. The text and scan branches remain separate.

[Gen-69](GEN69.md) learns which component owns a measurement. It reweights competing fields within the predicted family and separately predicts whether the request contains an omission, a contradiction or an unsupported feature. Three encoders must still agree. The independent reviewer requires distinct evidence for both shaft walls or for a planter’s side and floor. These decisions cover the same 15 programs. Scan reconstruction remains separate.

[Gen-68](GEN68.md) keeps the 15 legal programs and adds three learned queries for missing dimensions, spiral direction and clearance convention. The program still copies supplied numbers. Decimal arithmetic applies the selected sign and factor of two. A separate reviewer checks the values against local labels and can veto a draft. The three models must agree on every operation and source value. These changes do not teach new geometry or connect the scan and text encoders.

[Gen-67](GEN67.md) tests three text encoders trained from scratch with a shared development rule for deciding whether to ask. They must agree on entire editable graphs. Each encoder uses the same dimensions and attention depth as Gen-66. Added vocabulary changes the embedding count. There are still four families and fifteen possible programs. [Independent writing forms](WRITER_EVALUATION.md) provide a local evaluation path.

[Gen-66](GEN66.md) extends the text branch to 15 legal programs, including [four- and five-part shaft assemblies](MECHANISM.md). The model chooses operations, asks for clarification and associates source numbers with fields. A separate checker can reject inconsistent axes. The compiler supplies the two fits and assembly placements. The inspector tests a prescribed straight insertion sequence. Inventing interfaces, choosing fits, simulating motion and generating unrestricted assemblies remain future work.

[Gen-65](GEN65.md) adds a separate [text-to-design command](TEXT_DESIGN.md). A small transformer proposes one of 13 operation combinations and attaches supplied values. A fixed compiler builds plates, ring-and-seat pairs and cylindrical planters with optional relief, drains and a saucer. Named edits rebuild the linked solids. This is an early test of the graph interface. It does not yet unify the language and scan branches, learn the formulas between bodies or pass the language transfer gate.

[Gen-64](GEN64.md) evaluates reconstruction from six depth views. T1 predicts a limited operation list for one part. The fitter and the CAD kernel supply additional capabilities. Earlier [language](GEN15.md) and [curved-support](GEN16.md) prototypes have separate interfaces and narrower vocabularies. A successful export from a hand-authored script establishes that the kernel can build the object. Only an independently tested model-generated program can establish that the model learned how to design it.

## A shared representation for generation and editing

1. **Capture intent.** Encode the request, revisions, explicit dimensions, units, tolerances, material, process and functional requirements. Give each constraint its source and status. Separate requested values, measurements, proposed defaults and inferred dimensions. Preserve expressions such as “keep the flange twice as thick as the web” through subsequent edits.
2. **Resolve ambiguity.** Ask before guessing about a fit class, mating part, load, critical dimension, gear convention or production process that affects correctness. Offer visible, changeable defaults for an aesthetic choice. Preserve the last accepted design if constraints conflict. Explain the conflict in terms of the affected features.
3. **Plan across parts.** Use a text encoder and a shared transformer over parameters, sketches, features and assembly references. Optional encoders can contribute points, depth, drawings or a previous design. The decoder proposes a typed dependency graph in construction order. A reference must resolve to an existing entity with compatible units and geometry. Use stable feature names and geometric references, with explicit ambiguity handling when regeneration changes topology.
4. **Compile and execute.** Compile validated operations to a restricted CAD interface. Use the existing CadQuery and OCCT adapters for construction and solid checks. Preserve native sketches, constraints and expressions in FreeCAD where supported. Export a separate STEP solid for exchange and a tessellated mesh for printing. Report any lost editability. Treat generated code as untrusted and keep execution bounded and isolated.
5. **Inspect and repair.** Compute residuals against the request, the assembly and any evidence. Feed structured failures back to a bounded repair loop. Propose a local correction, rebuild affected dependents and recheck all constraints. Store the original draft and every repair. If a gap remains, ask for a decision or flag the design for review.
6. **Return a design for review.** Present the editable history, named parameters, a preview, explicit assumptions, failed checks and the export status. Distinguish geometric validity, process feasibility and engineering approval. A passed kernel check does not establish load capacity, fatigue life or certification.

Keep the scan branch as one source of optional evidence. A blank prompt with an attached scan is a reconstruction task. A text request with no scan is a generation task. A revision to a known object is an editing task. Report them separately even when they use the same decoder.

## Required capabilities

| Track | Required operations and relationships | Example acceptance case | Independent checks |
|---|---|---|---|
| Industrial parts with complex shapes | Fully constrained sketches, datum planes, B-splines, profiles, lofts, sweeps, shells, ribs, blends, hole features and linked patterns | Design a curved mounting support with two different end profiles, a swept rib and hole centres fixed to datums. Change the span without moving the fixed end or violating the minimum wall. | Compare drawing dimensions, profiles and tolerances in the specified datum frame. Inspect continuity, wall thickness, executable edits, closed solids and reopened exports. Flag missing load and process evidence. |
| Mating components | Multiple bodies, local frames, reusable interface parameters, tolerance ranges, contacts, clearances and degrees of freedom | Generate a ring and seat from a common nominal diameter. Change the shaft diameter and regenerate both parts. Generate a meshing pair of external spur gears from a ratio and centre-distance requirement. | Verify worst-case clearances at tolerance extremes, distinguish intended contact from interference, and test the assembly path. For gears check consistent module and pressure angle, ratio, tooth geometry, operating centre distance, backlash and interference across the rotation cycle. State the angular sampling resolution and its limits. |
| Ornaments and printable objects | Revolved or lofted vessel walls, controlled curvature, helical paths, relief, repeated motifs, variation along height and local smoothing | Generate a tapered vase with spiral relief from a text request alone. Change its height, twist direction and motif count independently. Convert it to a planter with specified drains. | Check the requested silhouette, motif count, seams, wall and floor minima, hollow interior, drainage or closed base as requested, self-intersections, manifold connectivity and slicer results for a declared printer profile. Use human judgments for aesthetic fidelity. |

A dimensioned cylindrical ring and its seat provide the first assembly test. For a requested clearance fit, compare the smallest seat bore with the largest ring outside diameter, and the largest bore with the smallest outside diameter. Check both ends of the permitted clearance interval. A nominally successful assembly can fail this test. For an interference fit, use the requested interference range and separately flag missing material and installation analysis.

## Dataset and training plan

* Store the initial request, answers, design graph, permissible alternatives, edits, measurements, CAD history, execution receipt and independent checks as related records. Keep human and licensed data subject to provenance, consent and split restrictions. Treat generated descriptions as synthetic.
* Start with programmatically verified design families and independent text descriptions. Vary dimension order, vocabulary, units, omitted details and conflicting constraints. Include negative examples such as a blocked drain, an infeasible blend, a broken reference or an assembly that collides only in motion.
* Reserve entire design families, profile generators, assemblies, creator groups and phrasing sources for evaluation. Keep related components, revisions, renders and paraphrases in the same split. Record geometric near-duplicate checks. Exclude evaluation-only assets and demonstration prompts from training and selection.
* Train operation, parameter, relation, reference and clarification predictions jointly with execution feedback. Include text-only examples from the beginning. Explicitly remove visual inputs on part of the training mix and evaluate text-only inference without rendering the target. An assembly target must include cross-part links. An ornamental target must retain editable curve and pattern controls.
* Compare the same program grammar with a deterministic parser, retrieval, raw model output, numerical repair and tool-assisted generation. Attribute precision to the stage that produced it. Use RunPod for all training under a generation-specific budget. Keep private data, existing checkpoints and test panels local.

## Implementation order and release evidence

| Milestone | Deliverable | Evidence required to advance |
|---|---|---|
| 1 · Text-only design | Specify the common graph, compile existing features, generate from a description and ask for omitted critical values. Include a construction example from each track. | An unseen request produces a reviewable design without target views. Named edits rebuild correctly. Report parser and retrieval controls alongside learned results. |
| 2 · Shape and fit | Extend the same graph with lofted and swept geometry, linked bodies, datum constraints and motion. | Curved support, ring-and-seat and gear-pair tests pass independent drawing and interface checks, including invalid requests that need clarification. |
| 3 · Ornament and manufacturing | Add controlled spiral relief, hollow forms, profile changes and process-aware inspection. | Unseen vase and planter designs retain requested features after edits. Verify geometry and slicer outcomes, then report physical trials separately. |
| 4 · Integrated validation | Run text-only, scan-only and mixed-input comparisons across all three tracks with the same model version. | Publish per-track and per-task success, conditional error among returned drafts, coverage, repair cost, missing information and confidence intervals. Check regressions on earlier tasks. |

Before each evaluation, freeze the acceptance thresholds, comparison methods, acquisition and repair budgets, independent cases and model versions. Count all attempts, including timeouts and refusals. Measure user intent, geometry, edit preservation and manufacturability separately. A high reconstruction score or a single demonstration cannot close a text-generation, assembly or ornamental-design finding.

## Planning estimate as of December 2026

These are overlapping development windows measured from Gen-64. They assume a developer working consistently on this project, regular CAD review, rights-cleared examples with construction histories, and separately authorized training runs. They are estimates for managing scope. No training purchase, delivery date or qualification is implied.

| Elapsed time | Intended result | What would delay it |
|---|---|---|
| 4–8 weeks | First text-only prototype for constrained plates and dimensional edits. Connect the existing tools to the new graph. | Underspecified questions or loss of references after edits |
| 2–3 months | Editable curved profiles, repeating spiral relief, hollow forms and the first ring-and-seat example | Loft failures, inadequate wall checks or shortage of paired text and geometry |
| 3–6 months | A narrow demonstration in each required track, including a gear pair and curved industrial support | Unreliable interface parameters, inconsistent dimensions or lack of independent motion checks |
| 6–12 months | Test generalization to unfamiliar design combinations, revisions, clarifications and execution-guided corrections | A gap between synthetic requests and new human prompts |
| 9–18 months | An engineering prototype with a documented operating envelope, reviewed tolerances and physical trials | Access to representative drawings, test parts, measurements and reviewers |
| 18–36 months or longer | Application-specific qualification where justified by the evidence | Process-specific engineering, safety analysis and independent approval requirements |

### Proposed size and design of the shared model

Start with a dense transformer trained from scratch. Use typed parameter tokens with separate units, numerical values, references and expressions. Let text and any supplied context condition a causal graph decoder. Allow cross-feature attention to the whole assembly. Mask illegal operations and invalid references. Use explicit pointer heads for entities, regression heads for inferred quantities and an exact copy path for supplied dimensions. A clarification head can leave a requirement unresolved. The execution layer owns deterministic construction, tolerance calculations and collision checks.

The first candidate is about **30–80 million** learned parameters. If the smaller models underfit verified data, compare an integrated **100–300 million** parameter candidate. Consider **0.5–1 billion** only after showing that the extra capacity improves held-out designs. There is no measured minimum size for this capability. One estimate for a dense decoder with shared input/output embeddings, ordinary attention and a feed-forward width of four times the hidden size is `12 × layers × width² + vocabulary × width`. This omits small bias and normalization terms, visual front ends and task heads.

| Illustrative configuration | Layers | Width | Shared vocabulary | Estimated decoder parameters |
|---|---:|---:|---:|---:|
| Small prototype | 14 | 384 | 8,192 | 27.9M |
| Wider prototype | 18 | 512 | 8,192 | 60.8M |
| Integrated candidate | 20 | 768 | 8,192 | 147.8M |
| Upper comparison | 26 | 896 | 8,192 | 257.8M |

Count all additional learned modules before comparing actual deployments. The numerical kernel contributes no learned parameters. These configurations size future experiments only. In [Gen-40](GEN40.md) the earlier 213M editor showed no measurable advantage over 6M on its narrow geometry task. That result cannot determine the right size for text-to-CAD.

### When to scale

1. Establish learning curves against unique verified designs and different human descriptions. First distinguish missing operations, sampling limitations and solver errors from capacity limits. Track vocabulary size and out-of-vocabulary rate with every language evaluation.
2. Compare models on the same held-out families, drawing requirements and repair budgets. Report actual training time, memory, inference latency and correct complete designs per unit of spend. Require reproducible gains across seeds and evidence of acceptable conditional risk and coverage on each track before promoting the larger model.
3. Compare a bounded weight-sharing transformer loop with an equal-compute dense decoder. Keep it separate from the external CAD repair loop so its value is measurable. Defer mixture-of-experts routing until there is enough training diversity to evaluate the individual experts and evidence that routing improves quality per cost.
4. Freeze deployment criteria with an engineer for each intended use. The project needs independent tests for manufacturing constraints, mating behaviour and physical function. Passing a visual similarity test cannot meet those criteria alone.
