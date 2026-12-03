# Phase 0 benchmark results

3 December 2026. The local development pipeline works. Proceed with the first CAD compiler and importer fixtures. Keep the existing production budget provisional until the GPU and representative import measurements are available.

## Geometry

The seeded run accepted **1,000 of 1,000** generated inputs in **169.4 seconds**. Every case produced an editable FreeCAD document and a STEP file. The reopened native document passed a width perturbation. CadQuery and direct OCCT rebuilt the same specification. Both the native STEP result and the CadQuery result passed dimensional checks and symmetric-difference comparisons against the direct OCCT solid.

| Case | Passed | Median per case | 95th percentile |
|---|---:|---:|---:|
| Block | 200/200 | 47 ms | 58 ms |
| Mounting plate | 200/200 | 465 ms | 606 ms |
| Tray | 200/200 | 131 ms | 157 ms |
| Tube | 200/200 | 86 ms | 108 ms |
| Washer | 200/200 | 86 ms | 108 ms |

Run totals include startup. Per-case times combine both processing stages. Mean times were 108 ms for the native workflow including STEP import, 11.5 ms for CadQuery and 9.8 ms for direct OCCT including analytical checks. These paths perform different work. Pairwise comparisons add time. Peak resident memory was 540 MiB in the main process and 163 MiB in the child. The native and STEP files total 14.70 MB.

Open the [editable fixture](results/cad/artifacts/plate-000000.FCStd) or its [STEP export](results/cad/artifacts/plate-000000.step). The regression suite changes width from 60 to 80 and 90 mm. Hole spacing follows at 50, 70 and 80 mm. A deliberately displaced equal-volume hole is rejected. All 14 tests passed. A second clean CPU environment also passed setup, environment inspection and the smoke run.

## Source coverage

The separate [read-only survey](results/sources/summary.json) parsed 45 shipped FreeCAD archives. Of these, 39 contained at least one valid single-solid embedded shape. That shape can be an intermediate feature. All 28 upstream CadQuery example scripts parsed and imported CadQuery syntactically. No external script was executed. No independent project has yet been certified for fully editable reconstruction. These results cannot estimate that yield.

## Model timing

The CPU run used a randomly initialized 97,536,768-parameter decoder with all 12 layers, the 16,384-entry output and 2,048-token context. After one warm-up update, four FP32 AdamW updates processed 8,192 timed tokens in 32.61 seconds, **251.18 tokens/s**. Training peak RSS before replay was 3.92 GiB. Restoring the 1.17 GB temporary checkpoint reproduced the diagnostic update with zero maximum logit difference. The checkpoint was discarded after verification.

These numbers measure compute with repeated procedural byte tokens. They establish neither CAD accuracy nor GPU throughput. The [training record](results/cpu-target/summary.json) contains the full configuration. This machine exposed no working CUDA device. No external compute was rented.

## Cost and remaining decisions

The geometry run consumed 0.195 CPU-seconds per accepted case. If 16 workers achieved 80% utilization at unchanged per-core performance, one million equally simple cases would take about 4.23 billed hours, or $3.17 at the illustrative $0.75 server-hour. This is a narrow scaling scenario. It excludes complex construction histories, rejection overhead on external inputs, dataset curation, rendering and storage. Retain the broader P2 allowance until those operations are measured.

Run the warmed ten-million-token CUDA target on intended hardware, repeat it and use the median throughput for the training forecast. Benchmark independent, licensed design families through the full translation path before revising extraction costs. The [forecast](results/forecast.json) intentionally leaves GPU cost unset.

## Reproduction

See [commands](README.md), [host details](results/host.json), [geometry summary](results/cad/summary.json) and [per-case checks](results/cad/checks.jsonl). Linux exposed an Intel i7-9750H and 30.21 GiB RAM. CPU training used five threads. FreeCAD 1.1.4 used OCCT 7.8.0 in a separate process. Snap revisions were FreeCAD 2904, Core 24 revision 2307 and KF6 Core 24 revision 69. The project used Python 3.14.4, CadQuery 2.8.0, cadquery-ocp 7.9.3.1.1 and PyTorch 2.15.0+cpu. Timings are single observations on a shared workstation. Formatting, reporting and regression tests were refined after the measured run.
