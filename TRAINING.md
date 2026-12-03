# Training benchmark

Run from the project root in the prepared Python environment. Use fresh output paths. All weights start randomly. No pretrained model, tokenizer, teacher or external data is loaded.

```sh
# Fast CPU check
python -m cadbench.train --preset smoke --tokens 8192 --output results/my-smoke

# Full parameter count, shorter sequences on CPU
python -m cadbench.train --preset target --device cpu --context 128 \
  --threads 4 --tokens 2048 --output results/my-cpu

# Phase 0 hardware measurement on a CUDA host with a CUDA-enabled PyTorch build
python -m cadbench.train --preset target --device cuda --context 2048 \
  --batch-size 4 --accumulation 16 --warmup 2 --tokens 10000000 \
  --output results/my-gpu
```

CUDA mode requires BF16 support and fails explicitly if unavailable. If memory is tight, use batch size 2 and accumulation 32, or 1 and 64, to retain 131,072 positions per optimizer update. Run at least three warmed GPU measurements on the intended hardware before revising the budget. Use the median and retain the range. Run the same context and batch setup intended for training.

## What runs

The smoke decoder has 98,624 parameters. The target decoder has 97,536,768 parameters, 12 blocks, width 768, 12 causal attention heads, rotary positions, pre-layer RMSNorm, SwiGLU width 2,048 and a tied 16,384-entry vocabulary. The CPU path uses FP32. CUDA uses BF16 autocast, FP32 master weights, scaled dot-product attention with backend selected by PyTorch, and fused AdamW. Both perform next-token cross-entropy, backpropagation, gradient accumulation, clipping at 1.0 and AdamW updates at a constant learning rate of 0.0003.

For timing, the benchmark cycles through 65,536 deterministic bytes of parameterized plate examples already resident on the training device. Each byte supplies one token ID. The large decoder still computes its full vocabulary projection. The final partial microbatch counts only requested targets in the loss. The final optimizer update may be smaller than usual. This isolates training compute and does not measure production ingestion, learned BPE, dataset coverage, instruction tuning or CAD quality. Repetition makes declining loss especially easy. Replace the timing stream with actual tokenized shards before a quality experiment.

## Reading results

The run publishes `summary.json` only after successful replay. Throughput counts measured targets and includes optimizer updates, synchronization and progress logging. It excludes initialization, warm-up, checkpoint I/O and replay. Host peak RSS is sampled before checkpoint verification and covers process lifetime to that point. GPU peaks report PyTorch allocations and reservations during measurement. Monitor total device usage separately for non-PyTorch allocations. Plan extra host memory and about 1.2 GB of temporary disk for a full checkpoint.

The replay probe saves weights, optimizer, RNG states, configuration, update count and stream position. It takes one additional short diagnostic update, reloads the on-disk state, repeats the update and compares loss and output logits within numerical tolerance. The checkpoint precedes the probe. Use `--keep-checkpoint` to preserve it. The CLI verifies restart mechanics within one process. It has no long-run resume scheduler.

For an initial compute forecast, divide two billion positions by measured target GPU tokens per second and 3,600. Multiply by a separate allowance for evaluation, I/O and checkpoints, then by the actual hourly rate. Short CPU checks cannot calibrate GPU costs. Record a fresh measurement after introducing multimodal inputs, sparse experts or a different context length.
