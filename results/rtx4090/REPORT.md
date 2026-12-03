# RTX 4090 Phase 0 results

All three full trials passed checkpoint replay. Timings measure training on repeated procedural tokens. They do not establish CAD accuracy.

| Microbatch | Timed tokens/s | Peak allocated GiB |
|---:|---:|---:|
| 1 | 39,633 | 3.04 |
| 2 | 84,581 | 4.41 |
| 4 | 104,908 | 7.13 |
| 8 | 96,589 | 12.58 |

Selected batch 4 with 16 accumulation steps.
Three repeats measured 30,000,000 tokens. Median throughput was 103,850 tokens/s (range 103,845–104,188).

Peak PyTorch allocation was 7.13 GiB and peak reservation was 7.56 GiB.
At $0.90/hour, a 2B-token run projects to 6.69 hours or $6.00 (observed speed range $5.98–$6.00). This includes a 25% time allowance.
The runner used approximately $0.09 of compute across recorded sessions. Setup, idle time, storage, taxes and interrupted sessions can add charges. Check actual billing in Runpod.

Download and verify results.zip. The runner does not stop or terminate a Pod.
