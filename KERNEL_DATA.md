# Direct Open CASCADE geometry collection

This archive contains 376 parameterized requests and 752 verified BREP states in millimetres. Each request has one nominal shape and one edited shape. Requests can share structure or equivalent geometry. Counts refer to records and states, without a claim of geometric uniqueness.

| Directory | Requests | Purpose |
|---|---:|---|
| synthetic | 192 | Additional generated designs for development |
| relative | 72 | Original edge-distance and reflection benchmark targets |
| relative-plus | 16 | Additional AI-written evaluation targets |
| seat | 96 | Counterbore and countersink benchmark targets |

**Keep all three evaluation directories out of training.** Their prompts and targets have already been used for measurement. The synthetic directory contains project-generated parameter sets without natural-language descriptions. It was generated separately from model fitting. Screen for geometric and family overlap before using any of it in a future training experiment.

In each directory, records.jsonl contains the request, the parameter patch, the relative path and SHA-256 digest of each BREP, the analytic volume, face count and shape comparison result. The summary pins the records file. State zero is nominal. State one applies the listed patch to the original parameters. The BREP files store solids. Their editable relationships live in the request JSON and can be reconstructed with the companion project.

## Construction and checks

The generator creates centered box stock directly with OCP bindings. It cuts cylinders for through holes and larger cylinders or truncated cones for seats. Each result must pass OCCT validity checks and analytical volume agreement. The generator writes BREP, reloads it, requires one solid and compares it against a separately constructed editable graph using bounds, cylindrical surfaces and Boolean differences. The edit must produce a conclusive shape change. All 752 states passed. Both paths share the OCCT kernel. No physical print, assembly, machining feasibility or independent kernel verification is implied.

For relative patterns, the request specifies the X and Y origins and which coordinate signs are reflected. Distances from edges remain fixed during stock resizing. For machined holes, the same named parameter can drive multiple features. A countersink with no depth has a fixed 90-degree included angle.

## Rebuild an editable example

Extract this archive into a directory called kernel-data under the companion project root. After project setup, run the following from that root with a fresh export directory.

```sh
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from cadbench import relative, machining
folder = Path("kernel-data/synthetic")
row = json.loads((folder / "records.jsonl").read_text().splitlines()[0])
request = row["request"]
compiler = relative if "pattern" in request else machining
compiler.export(request, Path("runs/reconstructed"))
PY
```

The companion project includes the generator and instructions for reproducing each partition. No cloud service is required.
