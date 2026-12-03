# Phase 0 benchmark results

3 December 2026. The local geometry benchmark and the Runpod RTX 4090 benchmark passed. Start the next pilot with microbatch 4 and 16 accumulation steps. Measure editable reconstruction and training on real CAD data before committing the production budget.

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

Open the [editable fixture](results/cad/artifacts/plate-000000.FCStd) or its [STEP export](results/cad/artifacts/plate-000000.step). The regression suite changes width from 60 to 80 and 90 mm. Hole spacing follows at 50, 70 and 80 mm. A deliberately displaced equal-volume hole is rejected. All 14 tests in the original run passed. A second clean CPU environment also passed setup, environment inspection and the smoke run.

## Source coverage

The separate [read-only survey](results/sources/summary.json) parsed 45 shipped FreeCAD archives. Of these, 39 contained at least one valid single-solid embedded shape. That shape can be an intermediate feature. All 28 upstream CadQuery example scripts parsed and imported CadQuery syntactically. No external script was executed. No independent project has yet been certified for fully editable reconstruction. These results cannot estimate that yield.

## Model timing

The CPU run used a randomly initialized 97,536,768-parameter decoder with all 12 layers, the 16,384-entry output and 2,048-token context. After one warm-up update, four FP32 AdamW updates processed 8,192 timed tokens in 32.61 seconds, **251.18 tokens/s**. Training peak RSS before replay was 3.92 GiB. Restoring the 1.17 GB temporary checkpoint reproduced the diagnostic update with zero maximum logit difference. The checkpoint was discarded after verification.

The [CPU record](results/cpu-target/summary.json) documents the local baseline. The workstation had no working CUDA device.

## RTX 4090 results

On one 24 GB RTX 4090, the full decoder sustained **103,850 tokens/s** at the median. PyTorch 2.8.0 used BF16 autocast, CUDA 12.8 and AdamW. Microbatches of 1, 2, 4 and 8 sequences reached 39,633, 84,581, 104,908 and 96,589 tokens/s respectively. All four passed replay. Batch 4 was fastest and used substantially less memory than batch 8.

Each longer trial used the same seed and configuration, two warm-up updates, 2,048 positions per sequence and 16 accumulation steps. A full update covers 131,072 positions. Timing includes optimizer work and excludes initialization, warm-up and checkpoint replay.

| Trial | Timed tokens | Tokens/s | Replay |
|---|---:|---:|---|
| 1 | 10,000,000 | 104,188 | Passed |
| 2 | 10,000,000 | 103,845 | Passed |
| 3 | 10,000,000 | 103,850 | Passed |

Peak PyTorch memory in the long trials was 7.13 GiB allocated and 7.56 GiB reserved. Driver overhead can add to device use. The cyclic byte stream measures training speed. Repetition makes loss easy to reduce. CAD design quality, generalization and production data loading remain untested. All three replay checks had zero maximum logit difference. Temporary checkpoints were discarded after replay.

The [raw archive](results/rtx4090/results.zip) includes the logs, hardware record and all seven measurements. Its SHA-256 matched the remote copy and the local verifier reproduced the forecast. Run the following from the project root.

```sh
.venv/bin/python -m cadbench.runpod --verify results/rtx4090/results.zip
```

## Rental and training estimate

The first Pod failed CUDA initialization even after restart. The replacement passed. Both were terminated and Runpod showed $0.000/hour afterward. The successful runner took 369 seconds, equivalent to $0.092 at $0.897/hour including container storage. The displayed balance fell from $20.00 to $19.78 across both rentals, a $0.22 decrease. Billing Explorer reports a one-hour lag, so this figure is provisional. No persistent volume was provisioned.

At the median, two billion positions take 5.35 GPU-hours. Adding 25% for evaluation, checkpointing and I/O gives **6.69 hours and $6.00** for one uninterrupted run at the same rate. The narrow repeat range measures timing variation on this host. At half the measured throughput the same scenario costs about $12. Data preparation, failed experiments, durable storage and engineering are separate. Keep the original planning allowances until a real corpus pilot measures these costs.

## Geometry cost and remaining decisions

The geometry run consumed 0.195 CPU-seconds per accepted case. If 16 workers achieved 80% utilization at unchanged per-core performance, one million equally simple cases would take about 4.23 billed hours, or $3.17 at the illustrative $0.75 server-hour. This is a narrow scaling scenario. It excludes complex construction histories, rejection overhead on external inputs, dataset curation, rendering and storage. Retain the broader P2 allowance until those operations are measured.

The [updated forecast](results/forecast.json) uses the median trial. Next, test independent licensed designs through the full translation path. Train a short pilot on packed, deduplicated CAD examples, measure end-to-end throughput and evaluate executable geometry on held-out design families.

## Reproduction

See [commands](README.md), [host details](results/host.json), [geometry summary](results/cad/summary.json) and [per-case checks](results/cad/checks.jsonl). Linux exposed an Intel i7-9750H and 30.21 GiB RAM. CPU training used five threads. FreeCAD 1.1.4 used OCCT 7.8.0 in a separate process. Snap revisions were FreeCAD 2904, Core 24 revision 2307 and KF6 Core 24 revision 69. The project used Python 3.14.4, CadQuery 2.8.0, cadquery-ocp 7.9.3.1.1 and PyTorch 2.15.0+cpu. Local CPU timings are single observations on a shared workstation. The final regression suite passed all 17 tests. Formatting, reporting and regression tests were refined after the measured run.
