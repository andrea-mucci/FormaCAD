# FormaCAD Gen-34 · CAD execution and feedback

[Engineering roadmap](ROADMAP34.md) · [Previous reconstruction pipeline](GEN33.md) · [Language review](GEN15.md)

Gen-34 gives FormaCAD a way to execute a structured proposal, measure the result and record the next decision. You choose the backend. The retry rule can restore explicit dimensions once. No model weights changed. Neural routing, free-form program synthesis and learned repair remain future work.

## Try a repair

Run from the checkout on Linux using the project virtual environment. Use a fresh output folder for each command. Keep outputs under the ignored runs directory.

```sh
umask 077
py=.venv/bin/python
"$py" -m cadbench.tools34 blender \
  --target '{"width":48,"length":29,"thickness":5,"diameter":12}' \
  --proposal '{"width":48,"length":29,"thickness":5,"diameter":0}' \
  --output runs/demo34
```

Open the second attempt's part.blend. The first attempt lacks the requested through-hole. Inspection rejects it and records the mismatch. The second builds the requested bore and must pass the same checks. Omitting the proposal runs the target directly. Read the accepted field in trace.json before using any artifact. A null value or missing final trace means no result was approved.

All five adapters support a centered rectangular plate with one optional centered through-hole along Z. Units are millimetres. Width, length and thickness run along X, Y and Z. Diameter zero selects solid stock. Dimensions are bounded at 1000 mm, with a 0.5 mm minimum stock dimension, nonzero bore and total diametral clearance.

| Tool | Editable output | Exchange output | Median clean run |
|---|---|---|---:|
| FreeCAD | Native box, cylinder and cut with expressions, Python | STEP, STL | 2.58 s |
| CadQuery | Python workplane program | STEP, STL | 4.44 s |
| Direct OCCT via OCP | Python kernel program | STEP, STL | 4.04 s |
| Blender | Blend scene with live Boolean when bored, Python | STL | 2.58 s |
| OpenSCAD | Parameterized SCAD | STL | 0.33 s |

Times include startup and inspection on one local CPU workstation, with three different clean cases per backend. Backend outputs and checks differ. These small timings are indicative.

The read-only inspector checks connected oriented manifold geometry, tunnel count, centered bounds, area, volume and bore surfaces including polygon chords. STEP checks reimport the solid, compare analytic volume and compute both Boolean differences against a reference. CadQuery, FreeCAD and OCP share OCCT ancestry. Agreement cannot rule out a shared kernel defect. These tests cover the stated plate family and provide no structural or print certification.

## Run complex reviewed designs

Use the existing language reader and resolve questions as described in [Gen-15](GEN15.md). Save the reviewed feature request from the review page. The native runner accepts parameters, features and optional relations, finish and edits. A full unresolved proposal is rejected. This route preserves the existing plate frame with the base at Z zero.

```sh
"$py" -m cadbench.native34 results/gen10/conversation/native/request.json --output runs/native34
"$py" -m cadbench.native_benchmark34 --jobs 2 --output runs/mixed34
```

The native worker compiles the existing mixed-feature graph, statically reimports CadQuery source, builds editable FreeCAD geometry and checks reopened STEP states against a separate workplane construction. It supports up to 16 feature groups and 16 edit probes within the existing compiler's vocabulary. It records a verified result or stops for review. Blender and OpenSCAD currently cover the simpler shared plate contract.

## Benchmarks and private supervision

```sh
"$py" -m cadbench.benchmark34 --train 4 --seed 34 --output runs/bench34
"$py" -m cadbench.decisions34 runs/bench34 --output runs/decisions34.jsonl
"$py" -m unittest tests.test_tools34 tests.test_mesh34 tests.test_solid34 tests.test_inspect34
```

Use `--tools cadquery occt` to run a subset. The full local benchmark gave the following results.

- All 15 clean executions passed. All 15 deliberately missing, extra or incorrectly sized holes were rejected and corrected on the next attempt. This measures a scripted retry with a known target.
- All 18 public mixed-feature fixtures passed across 90 original and edited states. A separate language example from Gen-15 passed the original and linked edit after resolving two references. These are development fixtures.
- Four additional synthetic designs per tool yielded 20 trajectories and 35 inspected calls. The two training views describe the same calls. They are too small and repetitive to establish generalization.

The benchmark keeps evaluation directories separate. Its train.jsonl pairs each proposed call and prior history with the resulting observation and scripted action. The decisions exporter regenerates the training case list, checks artifact hashes and trajectory structure, then places current inspection in the input and the next action and arguments in the label. Group by design across tools when splitting. The exporter requires completed successful training trajectories and retains their intermediate failures. Collect terminal failures, clarification and unavailable-tool examples before training a policy. Neither file is automatically added to human training data.

## Review Gen-33 topology

```sh
"$py" -m cadbench.review34 runs/my33 --output runs/review34.json
"$py" -m cadbench.review34 runs/my33 --tunnels 2 --output runs/confirmed34.json
```

Use a trusted local Gen-33 case with original and extended folders. The command reopens STEP files, verifies recorded tunnel counts and hashes the alternatives. It leaves both intact. If the counts disagree it withholds selection until the intended count is known. Supply that count only from independent evidence. Equal counts can still conceal different openings. Review dimensions and placement even when a candidate is selected.

For a retrospective check, pass scored case directories with `--replay`. Decisions precede reading reference metrics. Report conflicts, improvements held for review, regressions flagged, coverage and matching counts together. This is an optional downstream gate. It leaves historical generation and weights unchanged.

## Runtime boundaries

Tested with Ubuntu, Python 3.14 in a dedicated virtual environment, CadQuery 2.8, FreeCAD Snap 1.1.4, Blender Snap 5.3 and OpenSCAD 2021.01. The Linux worker needs Bubblewrap with namespace support, util-linux prlimit and the system Python runtime used by the virtual environment. The FreeCAD path currently uses the Snap layout in the project launcher. Blender uses its bundled executable directly when installed through Snap.

The new execution commands require isolation and have no unsandboxed fallback. Workers use private namespaces, no external network, a cleared environment, temporary home, read-only runtime mounts and one writable attempt directory for construction. The native route also reads the package source. Plate inspection remounts artifacts read-only. Each invocation limits wall time to 90 seconds, CPU to 60 seconds per process, address space to 8 GiB per process and individual files to 64 MiB. These are partial resource limits. They do not cap aggregate job memory, process count or total disk use. Use trusted runtimes, templates and local project files. Do not submit arbitrary scripts or hostile assets. Older commands, direct adapter integration tests and retrospective review run locally outside this boundary.

Keep traces, logs, prompts, checkpoints and artifacts private. Use a dedicated private output directory even outside version control. The CPU environment remains the default. The separate CUDA environment can train the joint Gen-30/31 models with `--device cuda`. No GPU is needed by the CAD workers.
