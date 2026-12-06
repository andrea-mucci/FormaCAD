# Gen-39 geometry supervision

A thin wall may lie entirely between coarse sample centers. Even a perfect coarse prediction can miss it. This exporter measures how much detail an adaptive method could miss if it refined only around visible coarse boundaries.

## Freeze and separate sources

Follow [reviewed Git intake](INTAKE32.md) and [the mixed code and data review procedure](INTAKE38.md). Preserve the actual grant, scope, credit, aliases, original bytes, pinned revision and tree. Record exclusions across all previous roles, including prior evaluation publishers. Append each frozen index before screening the next batch. Keep quarantined native files separate until rights, correspondence and editable replay have been checked.

Use one license per training release. Gen-39 keeps the existing ShareAlike training cohort and a separate MIT reserve. The older ShareAlike loaders retain their original restrictions. Evaluation may include MIT, CC BY 4.0 and CC BY-SA 4.0 under the reviewed private policy. Use at most one evaluation item per project and publisher. A license label alone cannot establish permission.

Keep credits, metadata, geometry, human text, captures, labels, reports and checkpoints private. Retain source notices and review derivative terms before any new use. Exclude evaluation labels, diagnostics and source metadata from fitting and model selection.

## Build a private target archive

Run once per release. The history file lists one earlier bounded index directory per line in the original admission order. Use a fresh private output directory. For evaluation use the corresponding policy, history and release with the role `evaluation_only`.

```bash
umask 077
mapfile -t prior < "$HISTORY"
.venv/bin/python -m cadbench.intake39 --role training \
  --root "$RELEASE" --evidence "$EVIDENCE" --policy "$POLICY" \
  --protected "${prior[@]}" --output "$PRIVATE_LABELS"
.venv/bin/python -m unittest tests.test_intake39
```

The exporter replays provenance and split checks, then independently samples the original triangles at 32³, 64³ and 128³ in the registered observation box. The manifest binds each supervision archive to the source fingerprint, license, credits, policy and ordered exclusions. The archives contain target labels only. Join the separately prepared observations by geometry fingerprint and keep every capture of a source together.

The usual scanline parity rule is unchanged when it succeeds. An odd crossing count can occur when a scanline hits a vertex. Only for that failure, shift the sampling centers by less than a millionth of a cell, try all three cyclic scan directions and restore the original axes. At least two directions must succeed and every successful result must agree exactly. The manifest records affected resolutions. Other failures stop export.

## Read and interpret the labels

```python
import numpy as np
from cadbench.intake39 import unpack

with np.load(label_file, allow_pickle=False) as data:
    occupancy32 = data["coarse"]
    occupancy64 = unpack(data["children64"])
    occupancy128 = unpack(data["children128"])
```

Arrays use Z, X, Y order. Each parent stores its eight direct child labels in one byte. The bit index is `4*dz + 2*dx + dy`. This permits random access to a block without expanding the full volume. A parent center and its child centers are separate samples.

The diagnostic starts from perfect coarse labels. It gives perfect child labels to the six-neighbor material boundary and copies the parent everywhere else. Outside the box is empty. The manifest counts parents needing any correction, missed parents and missed children. It also compares component, tunnel and cavity counts for the coarse grid, this hypothetical refinement and the full fine grid. These numbers measure a limitation of the selection rule. They are unavailable at inference and cannot establish reconstruction accuracy. Matching counts alone can hide displaced openings. Surface topology assumes a single embedded closed shell.
