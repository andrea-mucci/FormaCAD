# FormaCAD

FormaCAD is an experimental language-to-CAD system for editable mechanical parts. Describe a plate, its features and the dimensions that should change together. Review the proposed design, then export a parametric FreeCAD document, a CadQuery program and verified STEP solids.

**[Gen-3 results and reproduction](GEN3.md)** · [Learned segmentation](SEGMENT3.md) · [Neural formulas](FORMULA3.md) · [Independent challenge](BLIND3.md) · [Gen-2](GEN2.md) · [Gen-1](GEN.md)

Gen-3 learns where operations begin and how several dimensions drive another. You can combine operations in one sentence. Give explicit measurements, then append dimension relationships as separate sentences. Review the predicted boundaries, references and units. The supported geometry remains rectangular plates with up to 16 feature groups.

On eight separately authored layouts with four descriptions each, Gen-3 solved 22/32 valid prompts versus 10/32 for Gen-2. Both rejected all eight invalid prompts. These are small, paired tests. See the [full comparison](GEN3.md#measured-results) for failures and regression coverage.

After setup, run the included example from the project root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'import json; print(json.load(open("results/gen3/example/proposal.json"))["prompt"])')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen3 --output runs/my-design
```

Open the generated review page locally. See the [editable FreeCAD example](results/gen3/demo/part.FCStd) and [CadQuery source](results/gen3/demo/part.py). To explore the measured cases offline, run `.venv/bin/python scripts/gen3-report.py results.html` and open the resulting file.

<details>
<summary>Earlier milestones and datasets</summary>

Start with the [whole-design transformer](CONTEXT.md) for cross-operation attention, relative parent selection and explicit dimension sharing. Try the [linked pocket example](results/context/example/review.html).

For the earlier mixed designs, select `--mode frame-cnn-checked` explicitly. Automatic routing is unchanged. Start with the [transformer and parent-linked geometry comparison](FRAME.md). Open the [interactive example](results/frame/example/review.html) to edit the compound rotation and attached cuts.

The [earlier shared CAD model](GENERAL.md) covers inclined holes, reflected placements and dependent cuts. Try the [interactive example](results/general/example/review.html).

The preceding [unified neural CAD model](UNIFIED.md) combines placements, linked dimensions and different operations in one editable part. Try the [offline review example](results/unified/example/review.html).

The preceding milestone covers [relative placement, machining and the direct OCCT dataset](FEATURES.md). The [earlier placement guide](BINDING.md) covers feature assignments and interactive review. The previous [language benchmark](LANGUAGE.md) covers the whole-prompt parser. For custom hole and slot coordinates, see [editable sketch placement](PLACEMENT.md). The [first hybrid CAD model](HYBRID.md) remains available for comparison. The [first CAD language model](PILOT.md) provides the previous baseline. Earlier reports cover [community reconstruction, edit reliability and synthetic data](COMMUNITY.md). Earlier work includes [the four Phase 1 milestones](MILESTONES.md) and [independent community results](CORPUS.md). The preceding release covers [B-splines, lofts, sweeps and attached planes](SPATIAL.md). See [original sketch constraint recovery](CONSTRAINTS.md) for the preceding milestone. The [curves, revolutions, finishes and patterns guide](CURVES.md) includes editable examples. See the [previous conversion guide](EXPANDED.md) for planar sketches. Open the [constrained PartDesign example](results/phase1-expanded/plate/part.FCStd) or run `make partdesign-demo` after setup. The [first conversion milestone](PHASE1.md) documents the manifest and evidence grades. The original Phase 0 measurements remain in [RESULTS.md](RESULTS.md).

This project measures the cost and correctness of a small CAD workload and exercises a randomly initialized language model. See [measured results](RESULTS.md), [FreeCAD setup and edit example](FREECAD.md) and [training details](TRAINING.md).

</details>

## Run locally

A fresh checkout or extracted archive needs Linux x86-64, GNU Make, uv, CPython 3.14 and a compatible FreeCAD 1.1 installation. Allow several GB for packages and a temporary 1.2 GB checkpoint. The CPU dependency snapshot pins versions for this platform. FreeCAD uses a separate native Python and OCCT runtime. The launcher defaults to the installed Ubuntu Snap layout. See FREECAD.md for other installations.

Run commands from this directory. Use a fresh output name for every run.

```sh
make setup                      # only needed to install or check the local CPU environment
make doctor                     # report CPU, memory, package versions, CUDA and FreeCAD
make test                       # includes a five-part end-to-end FreeCAD run
make smoke OUT=runs/quick       # 15 CAD cases and a tiny training loop
make cad COUNT=1000 OUT=runs/pilot
make cpu-target OUT=runs/pilot  # full decoder, short CPU timing run
make forecast OUT=runs/pilot
```

Use the Make targets to select the correct environment. The CPU snapshot is requirements-cpu.lock. Running a generic dependency resolver against pyproject.toml alone can select different wheels. The results directory contains the original measurements. The repository includes model checkpoints and selected CAD examples. Environments, caches and bulk regenerated CAD files are excluded.

## CAD benchmark

1. cadbench/fixtures.py emits deterministic dimensions in millimetres. Seed 17 gives 200 cases per named category at the default count. Washers and tubes share a construction. Dimensions can repeat. These are timing fixtures with limited geometric diversity.
2. scripts/freecad-python launches cadbench/freecad_worker.py outside the CadQuery interpreter. It builds expression-driven native parts, reopens each one, recomputes, exports STEP and tests a width edit. Plate edits also check mounting positions.
3. cadbench/geometry.py builds each recipe independently with CadQuery and the direct OCCT Python bindings in OCP. All paths share the OCCT kernel family. Analytical checks cover topology, volume, position and fixture-specific features. The validator also compares both directional Boolean differences against the direct build. Failed comparisons cannot pass.
4. cadbench/bench.py joins results by ID. input.jsonl records the workload, native.jsonl records the worker, checks.jsonl contains measurements and failures, and summary.json includes timing, memory, versions and counts. A failed record makes the command exit nonzero. Consult native.log for startup errors. The FreeCAD batch timeout defaults to one hour. Partial runs without a summary are incomplete.

Per-backend timings include validation. FreeCAD also includes native save, reopen, edit, STEP export and reimport. The two symmetric differences are charged to the overall case. These scopes differ. Use the full run for capacity estimates. Process RSS peaks are separate high-water marks. The benchmark uses one batch worker, with possible native library threading. Parallel scaling remains unmeasured.

## Survey independent sources

```sh
.venv/bin/python -m cadbench.inventory --freecad /path/to/native-files \
  --cadquery /path/to/example-scripts --output runs/survey
```

Either source directory can be omitted. The survey reads FCStd metadata and embedded B-Reps and parses Python syntax without executing repository scripts. Use trusted inputs. Native parsers run in the local process and the launcher is not a security sandbox. A successful parse does not establish a valid final body, recoverable history or permission to train. All records are marked unapproved. No external design was used for model training.

To reproduce the included survey, use the usr directory in FreeCAD Snap revision 2904 and the examples directory from [CadQuery v2.8.0](https://github.com/CadQuery/cadquery/tree/fb4c6d41863aee270c46ab64397f0d2675e74be0/examples). Relative paths and file hashes are in results/sources/inventory.jsonl. The external files are not bundled.

## Run the complete RTX 4090 suite

Follow the [Runpod setup guide](RUNPOD.md). Upload the small cad4090.zip built by `make runpod-package`. It uses the Pod's existing CUDA PyTorch environment and runs a batch sweep, three independent timings and checkpoint replay. Use `make runpod-rehearsal` locally to test orchestration with a tiny CPU model. The original single-run target remains available below.

## Run one GPU measurement manually

Use an NVIDIA host with BF16 support. Select a PyTorch wheel index compatible with its driver from the [official installation guide](https://pytorch.org/get-started/locally/). For example, on a host supporting the CUDA 13.2 build, run the following. The training target alone requires PyTorch and Python, so a preconfigured GPU host can skip setup-cuda and pass GPU_PY=/path/to/python to make gpu-target.

```sh
TORCH_INDEX=https://download.pytorch.org/whl/cu132 make setup-cuda
make gpu-target OUT=runs/gpu1
make forecast OUT=results GPU=runs/gpu1/gpu-target/summary.json
```

The GPU target is a separate environment and has no CPU fallback. Transfer its summary back to the CPU project if the machines differ. Repeat with fresh directories and compare rates. For smaller VRAM use the microbatch options in TRAINING.md. The forecast accepts only warmed full-size CUDA runs with at least ten million measured tokens and a verified checkpoint. Change price and utilization assumptions with `.venv/bin/python -m cadbench.forecast --help`.

## Next implementation boundary

Keep the restricted fixture schema as regression coverage. Phase 1 should add source-aware feature translation, a versioned typed intermediate representation, protected dimensions, native round trips and execution isolation before processing external programs. Retain separate acceptance counts for each source and feature type. Replace timing bytes with tokenized, lineage-split design records before evaluating model quality.
