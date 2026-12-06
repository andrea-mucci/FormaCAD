# A local training plan for FormaCAD

Keep the current experiments on the existing workstation. The first useful spending decision is whether a larger model produces more correct, editable parts per hour on unseen designs. The [14B and 32B scenarios](SCALING39.md) are long-term dense pretraining estimates. No such run is required for the current editor.

## What fits locally

The [shared study](SHARED40.md) fits three editor sizes on a 6 GiB GPU. A separate capacity test runs actual FP32 forward, backward and AdamW updates on artificial short sequences. It uses the editor interface and attention mask with a different head count. It excludes the field network, section bridge, image preprocessing, validation and CAD execution. It discards the weights and measures no design quality.

| Editor parameters | Peak allocated GPU memory | Seconds per update |
|---:|---:|---:|
| 6,005,021 | 0.12 GiB | 0.057 |
| 28,533,533 | 0.53 GiB | 0.058 |
| 101,026,845 | 1.88 GiB | 0.154 |

These are short runs on a GTX 1660 Ti with other workstation jobs active. Each used three warm-up steps and 20 timed steps, four sequences per step and 25 positions per sequence. PyTorch allocation excludes the CUDA context, cached reservations and other applications. Repeat with representative inputs, longer timing and the intended batch before scheduling a full experiment. Longer histories, larger views and more simultaneous examples can increase memory substantially.

```sh
for size in small medium wide; do
  .venv-gpu/bin/python -m cadbench.pilot40 --device cuda --size "$size" \
    --batch 4 --steps 20 --planned-steps 10000 --wall-watts 150 --price-kwh 0.30
done
```

Replace the power and tariff with measurements. For example, at an assumed 150 W for the whole computer and €0.30/kWh, one hour costs €0.045 and a continuous day costs €1.08. These figures exclude equipment, wear and staff. The calculator extrapolates the same short workload. Ten thousand such updates cover only one million sequence positions, including repeated and padded inputs. This cannot establish the cost to train a useful 100M model from scratch.

## How to spend less

1. Cache registered observations, validated CAD executions and frozen spatial features. Train competing editors against identical cached examples. Regenerate a cache when its encoder or input hashes change.
2. Grow from our own smaller checkpoint, preserving the learned predictions at initialization. Compare against continued training at the original size. Count accepted edits, incorrect edits and unnecessary questions on independent designs.
3. Let the model choose operations, references and corrections. Use FreeCAD, CadQuery and OCCT for exact geometry, dimensional checks and replay. Add failures and verified corrections to the next training split after exclusions. Keep independent test designs protected.
4. Spend effort on distinct editable histories and human requests before repeating more renders. A small specialist with reliable checks is a useful deliverable. Broader geometry and language remain research goals.
5. Use intermediate widths to locate the smallest model that meets a measured target. Test microbatches and gradient accumulation if memory becomes tight. Compare time to a verified result. Keep the smaller checkpoint when the wider one provides no dependable gain.
6. Consider short rented runs only for demonstrated memory or turnaround limits. Measure throughput on nonprivate fixtures first. Include startup, idle time, storage, applicable taxes and a shutdown margin in the ceiling. Verify deletion and charges. Permission to rent hardware does not grant permission to transfer private examples, caches or weights.

Sparse experts still require storage and training signal for every expert. Quantization helps deployment. Adapter tuning needs a useful starting model. None of these techniques makes a fully trained independent dense 14B model affordable on this workstation. We can revisit adapters on our own weights once the base model is strong enough.

## Actual shared training

The largest completed continuation used 213,065,421 parameters, including 213,016,223 trainable parameters. Its five editor blocks have width 2,304 and 48 heads each. The two 500-update fits took 408 and 519 seconds on the local GPU, including intermittent cooling pauses. Peak allocated tensor memory was 3.79 GiB. Each checkpoint occupies about 852 MB. The initial editor predictions agreed with the parent to within 0.000004 on a numerical probe. Copied attention weights diverged in both fits.

These runs reuse earlier training, cached spatial features and short requests. They demonstrate a feasible local width with room for the desktop and CUDA runtime. Longer sequences, full spatial training and larger batches require a new memory measurement. There was no cloud rental. At the illustrative whole-machine power and tariff above, the two wider fitting intervals together would cost about €0.012 in electricity. Actual power was not metered. Dataset generation, evaluation, earlier training and idle time are excluded.
