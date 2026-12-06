# Scaling a CAD transformer trained from scratch

> **Speculative historical scenarios.** No FormaCAD scaling curve supports these parameter targets, token budgets, throughput assumptions or prices. The Gen-40 comparison found no gain at 213M. These tables do not justify a training purchase.

The long-term target is 70B or more parameters. A trillion total parameters is a possible later experiment with sparse experts. Count shared layers, routed experts, frozen parameters and mean active parameters per token separately. A parameter target alone says little about reliability on unseen parts.

## Illustrative cost of one training run

These scenarios assume 250–400 sustained TFLOP/s per GPU and $5.54 per H100 GPU-hour, an example [Lambda cluster list rate](https://lambda.com/pricing) for 256 devices. Larger allocations require their own quote and throughput measurements. All figures are USD. Token budgets are assumptions for planning. None has been validated as optimal for multimodal CAD.

| Total | Active per token | Training tokens | GPU hours | Rental | BF16 weights |
|---|---|---|---:|---:|---:|
| 70B dense | 70B | 1.4T | 408k–653k | $2.26M–3.62M | 140 GB |
| 70B routed | 10B | 1.4T | 58k–93k | $323k–517k | 140 GB |
| 1T routed | 50B | 15T | 3.13M–5.00M | $17.31M–27.70M | 2 TB |
| 1T dense | 1T | 20T | 83.33M–133.33M | $461.67M–738.67M | 2 TB |

At 256 GPUs the dense 70B example would take about 66–106 days. At an assumed 1,024 GPUs sustaining those rates the routed example would take about 127–203 days. At 8,192 GPUs the dense trillion example would take about 424–678 days. Cluster size does not guarantee throughput. At the same token count and effective throughput, activating 5% of weights cuts the leading compute term by a factor of 20. Routing may reduce throughput substantially. All experts still need storage and enough diverse examples to learn.

The [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) describes 671B total, 37B active, 14.8T pretraining tokens and 2.788M H800 GPU-hours for official training. This is a useful scale reference with different hardware, precision, architecture and data.

Recompute a scenario locally with measured throughput. The calculator uses roughly six floating-point operations per active parameter per token, divides by effective throughput and multiplies GPU-hours by the rental rate. It makes no purchases.

```sh
.venv/bin/python -m cadbench.scale39 --total-b 1000 --active-b 50 --tokens-t 15 \
    --sustained-tflops 250 --hourly 5.54 --gpus 1024
```

Budget separately for collecting and licensing data, CAD execution, preprocessing, staff, evaluations, failed trials, post-training, storage, networking and serving. Long-context attention, image and point encoders, imbalance, activation recomputation and checkpoint stalls need measured corrections. A rough 16 bytes per parameter for mixed-precision Adam training gives 16 TB for 1T before activations, buffers, replicas and checkpoint copies. This requires distributed sharding and fast interconnects. Four-bit raw weights alone would still occupy about 500 GB at inference.

## Dense 14B and 32B budgets

For a smaller cluster, [Lambda lists 64 H100s](https://lambda.com/pricing) at $5.85 per GPU-hour with a two-week minimum. Assume 20 training tokens per parameter, one uninterrupted run and the same sustained throughput range as above. The reservation column includes the minimum term, assumes proportional billing thereafter and excludes tax and all other costs listed above. Confirm actual terms before booking.

| Dense size | Tokens | GPU hours | Days on 64 | Usage cost | With minimum | BF16 weights / Adam state estimate |
|---|---:|---:|---:|---:|---:|---:|
| 14B | 280B | 16,333–26,133 | 10.6–17.0 | $95,550–152,880 | $125,798–152,880 | 28 / 224 GB |
| 32B | 640B | 85,333–136,533 | 55.6–88.9 | $499,200–798,720 | $499,200–798,720 | 64 / 512 GB |

For the same number of tokens, leading compute scales roughly with active parameters. Here 32B processes more tokens as well, so its estimated work is about 5.22 times the 14B run. CAD execution, vision and spatial encoders can change the ratio. Use the following command at both 400 and 250 TFLOP/s. For 32B substitute 32 for both sizes and 0.64 for tokens.

```sh
.venv/bin/python -m cadbench.scale39 --total-b 14 --active-b 14 --tokens-t 0.28 --sustained-tflops 400 --hourly 5.85 --gpus 64 --minimum-days 14
```

## Evidence required before each increase

1. **5–10M, then 30–100M.** Train matched sizes and data budgets on the same split policy. Log tokens by modality, unique designs, validated editable trajectories, author diversity and repetitions. Plot holdout quality against GPU-hours. Compare direct geometry measurements, disconnected controls and the smaller model. Stop scaling when improvements fall within run variation or geometry checks regress.
2. **300M–1B.** Mix operation graphs, natural requests, views, partial scans, geometry and execution feedback. Predict attachment planes, cross-feature references and edits with locked dimensions. Require improvements on unseen creators, families, camera conditions and native rebuilds. Measure end-to-end cost per verified editable result, including abstentions and tool calls.
3. **3–7B, then 13–30B.** Fit empirical learning curves across model size and unique data. Test distributed recovery, precision, sharding and checkpoint restart. Compare dense and routed variants at equal active compute. Audit routing balance, dropped tokens, expert use by task and memory per served design.
4. **70B+.** Require independent evidence of continued gains, adequate licensed training volume, a measured cluster pilot, an explicit budget and a practical serving plan. Private data stays local unless separately authorized for a specific environment.
5. **Optional 1T routed.** Proceed only if additional experts improve cross-domain engineering results at acceptable cost. Track training examples per expert, communication overhead, long-tail geometry failures and the benefit of a smaller distilled deployment.

A CAD token may encode a number, operation, image patch or spatial feature. Measure the actual encoder and decoder work. Repeated views of the same mesh are correlated. Keep them together in one split. A trillion-token corpus cannot be assumed available by counting generated views as independent designs.
