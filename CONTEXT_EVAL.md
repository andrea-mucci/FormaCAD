# Reproducing the whole-design comparison

With the project environment active and all four context checkpoints available, run these commands from the repository root. Use a new output directory for each geometry run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m cadbench.context_eval --output runs/context-full --jobs 6
.venv/bin/python -m cadbench.context_eval --output results/context --verify
```

The first command reruns all predictions and geometry checks. The second replays the saved benchmark decisions, including editable bindings, questions, refusals and raw pointers. It checks the trial, checkpoint and score hashes, then recomputes all totals from the saved geometry outcomes. Last-bit logit differences are allowed. Prediction times include the extra pointer diagnostic and exclude geometry.

For a faster geometry run add `--reuse-frame`. This checks the historical trial and score files and accepts a stored geometry outcome only within the same trial when every proposed request and ordered measurement binding matches one of the checked historical predictions. Any unseen proposal triggers a rebuild of the entire trial. The [summary](results/context/summary.json) records the number reused. Each [case](results/context/scores.jsonl) has a `reused_frame` flag. Every new contextual case gets a geometry check. With either command identical proposals within a trial share checks. A refusal always fails and retains its own error message.

## Reading the results

- Historical and coordinate-probe cases preserve the [previous geometry protocol](FRAME.md). Both local baselines use explicit axis checks. The evaluator requires their per-design nominal and edited outcomes to agree with the published results.
- For the new [paired cases](CONTEXT_DATA.md), each target is built by two construction routes using the OCCT kernel. Each edit starts from the nominal design and must change the reference solid. An exact request with identical edit bindings shares that verified build. Otherwise each edit is transferred by its original measurement occurrence and the predicted solid is compared with the target. A pass requires success at nominal and after every edit.
- The pair denominator covers the new contextual suite only. Both designs in a pair must pass. Gains and losses compare the same designs against the checked CNN. Additional paired comparisons use the selected context model as the first operand.
- Parent counts span all expected child references, including rejected prompts. The raw pointer diagnostic scores the first parse before geometry checks. Missing pointers count as misses. The local baselines have no such pointer, so their raw counts are inapplicable. Decoded parent accuracy checks feature IDs on returned requests. A correct attachment alone does not guarantee correct geometry.
- All three seeds are evaluated on the same new designs. They share data and the frozen CNN. Selection uses validation loss. Per-seed counts measure sensitivity to training randomness on this fixed suite.
- See the [model notes](CONTEXT_MODEL.md) for the diagonal attention intervention and symbolic parent ranking control. Neither changes training. The numeric normalization still uses information across operations when attention is restricted.
