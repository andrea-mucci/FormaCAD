# Reproduce the two real section evaluations

The [replay command](formacad/cli/replay_sections.py) regenerates simulated captures from the retained evaluation meshes and reruns inference. It replaces local Python wrappers with a private JSON file containing paths. No code from that file runs. Keep the file, original inputs, output and logs outside Git.

Use the locked Python environment from [reproduction](REPRODUCTION.md). Use the same device and numerical libraries as the reference run when checking exact equality. The historical references used CUDA. CPU is the default and can give different decisions.

## Inputs

Create a private JSON file following this example. Each relative value resolves from the directory containing that file. Use absolute entries inside the inventory list. Preserve the order of releases and the pairing of each parent checkpoint with its study directory. The frozen inventories and panels also need their original mesh locations to remain accessible.

```json
{
  "index_list": "inventory-list",
  "training": ["release-a.json", "release-b.json", "release-c.json", "release-d.json", "release-e.json"],
  "standing": "standing-panel",
  "parents": ["first/metric.pt", "second/metric.pt"],
  "studies": ["first", "second"],
  "standing_reference": "historical-sections",
  "extension": "additional-panel",
  "study": "residual-fits",
  "extra_reference": "additional-results"
}
```

* Supply the original inventory directory list and the ordered Gen-38 through Gen-42 training manifests used to freeze the [standing panel](REAL_BENCH.md). Include its panel file and checksum.
* Supply both parent files and the corresponding directories with direct and feedback checkpoints. The historical sections reference contains the original standing evidence and summary.
* Supply the frozen extension and [residual study](BALANCE.md), including all four restricted weights, evidence and summary. The additional reference contains the original extension evaluation evidence and summary.

## Run

From the tracked checkout, choose a fresh external output directory.

```sh
umask 077
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
python -m formacad.cli.replay_sections "${PRIVATE:?}/bindings.json" "$PRIVATE/replay" --device cuda --workers 2
```

The command checks the frozen release and reconstructs the standing capture cache. It evaluates historical heads on that panel and residual heads on the additional panel. It verifies the extra captures and recomputes their aggregate. A successful run requires byte equality of both summaries and both per-case evidence files against the supplied references. Missing cases remain in the denominator. Only counts print. The final `matched.json` appears after all checks pass. A failure can leave partial private outputs. Retry in a fresh directory.

This verifies prediction replay with trusted retained inputs. It does not regenerate training, authenticate local references, establish physical accuracy, or show that the two different sets of heads generalize across panels. Keep both panels evaluation-only. An exact same-machine match leaves cross-host portability untested.
