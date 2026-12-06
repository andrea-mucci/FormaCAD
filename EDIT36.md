# Gen-36 channel editing

The [Gen-35 geometry study](GEOMETRY35.md) found that longer training improved reconstruction but increased wrong edits in one seed. This experiment preserves both extended checkpoints' geometry predictions and retrains the parts that interpret short channel requests.

## Reproduction

Use the 2,048-shape Gen-28 corpus and the extended Gen-35 checkpoints. The first two commands can be skipped when those artifacts already exist. Keep every output local. Use a fresh destination and trusted weights.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv-gpu/bin/python
"$py" -m cadbench.organic28 --output runs/shapes35 --count 2048
"$py" -m cadbench.geometry35 --root runs/shapes35 --output runs/extended35 --extended-only --device cuda
"$py" -m cadbench.edit36 --root runs/shapes35 --prior runs/extended35 --output runs/edit36 --device cuda
```

The local run reused cached Gen-35 features. The command regenerates them from the corpus. CPU users can change interpreter and pass `--device cpu`. Different devices can yield different fits.

- Add 256 procedural fluted shapes beginning at index 3,800,000. The training pool now contains 2,304 recipes. Record observations, recipes, language splits and digests privately. Reject duplicate recipes across splits.
- Expand 35 synthetic training phrases to 230 within the existing vocabulary. Contrast all versus one, open versus close, and vague requests that need clarification. Reserve exact token sequences for calibration and testing. Related templates and words occur across splits. No human or downloaded examples enter this experiment.
- For each of seeds 2901 and 2902, update the text embedding and action projection, 7,877 of 1,230,941 parameters. The attention mask keeps text out of geometry prediction. Use 400 AdamW steps with cosine decay from 0.006, gradient clipping at 1 and eight sampled pairs per intent per step. This draws 16,000 pairs with replacement per seed. Recalibrate temperature and abstention on the original 64 calibration designs.
- Evaluate on 64 fresh shapes beginning at index 3,900,000. Each sees 20 held-out synthetic instructions and ten earlier evaluation phrases. Repeated instructions and seeds share shapes. Treat this as a small development benchmark. Additional optimization, language diversity and more shapes changed together.

## Results

Each row covers 1,280 trials on the new wording. A reviewed source supplies the correct starting recipe. Score the resulting through count, allowing different operations with the same effect. A wrong proposal includes an edit when clarification was required. Across both wording suites and both versions, 116 distinct proposed recipes were rebuilt and checked for mesh validity and expected topology.

| Model | Correct edits | Wrong proposals | Correct questions | Missed edits |
|---|---:|---:|---:|---:|
| Gen-35 seed 2901 | 486 | 289 | 411 | 94 |
| Gen-36 seed 2901 | 600 | 41 | 608 | 31 |
| Gen-35 seed 2902 | 523 | 118 | 519 | 120 |
| Gen-36 seed 2902 | 624 | 10 | 632 | 14 |

On earlier wording with the same fresh shapes, both adapted seeds made all 324 feasible edits and asked on the other 316 trials. The original seeds each made 283 correct edits, with 40 and zero wrong proposals respectively.

**Predicted starting state.** Use the inferred counts to interpret the same requests. Require both starting counts and the resulting through count to be correct. Across the two seeds, correct proposals rose from 942 to 1,144 and wrong proposals fell from 472 to 130 on the new wording. This diagnostic scores discrete states only. Full dimensions still need inspection. Raw reconstructed recipes matched their respective baselines exactly, averaging 74.80% IoU on a 48³ grid. Channel states matched on 60 and 61 of 64 shapes. Lobe counts matched on only 41 and 14.

**Inverse requests.** Start with the reviewed recipe, request one feasible opening or closure and regenerate observations for the inverse instruction. Stop on a wrong proposal or question. Success requires an identical final recipe and normalized mesh digest. Across 128 two-turn sequences, exact restorations rose from 16 to 110. Seed 2901 improved from 0 to 46 and seed 2902 from 16 to 64. The adapted runs stopped on ten wrong proposals and eight questions, all from seed 2901. These sequences reuse the transfer wording.

**Optional agreement check.** After examining individual results, we tested requiring the two checkpoints to agree on both operation and through count. With reviewed sources, Gen-35 agreed on 483 correct and 104 wrong edits. Gen-36 agreed on 558 correct and zero wrong edits, asking on 90 feasible edits and all 632 cases needing clarification. This exploratory result reuses the same test suite. Keep human review enabled.

## Independent agreement check

We froze both checkpoint choices, the agreement rule and 30 new synthetic phrases before scoring 48 additional shapes beginning at index 4,000,000. No thresholds or weights changed. Exact token sequences and recipes were disjoint from the earlier splits. The same generator, vocabulary and canonical ordering still apply. Each row covers 1,440 requests with reviewed starting recipes.

| Agreement policy | Correct edits | Wrong proposals | Correct questions | Missed edits |
|---|---:|---:|---:|---:|
| Gen-35 | 558 | 160 | 542 | 180 |
| Gen-36 | 670 | 0 | 696 | 74 |

The adapted pair completed 670 of 744 feasible edits (90.05%). It unnecessarily asked on 31 close-all, ten open-next and 33 close-last requests. The baseline made 152 wrong proposals on vague requests and eight on open-all requests. The zero observed errors apply only to proposals on this narrow synthetic suite. Test human wording, out-of-family geometry and incorrect source recipes separately. Future tuning should reserve another untouched evaluation set.

## Use the checkpoints

Each adapted checkpoint works with the existing `cadbench.joint30 edit` command. For agreement, use this Python API with a reviewed fluted source containing its record and observations. It checks the supplied recipe against regenerated evidence before writing a proposal or a question. Set `step=True` for optional STEP export.

```python
import json
from pathlib import Path
import numpy as np
from cadbench.edit36 import consensus_edit

models = Path("runs/edit36")
source = Path("runs/reviewed-source")
record = json.loads((source / "record.json").read_text())
with np.load(source / "observations.npz", allow_pickle=False) as arrays:
    result = consensus_edit(
        [models / "edit-2901.pt", models / "edit-2902.pt"],
        record, arrays, "open one more blind bore", Path("runs/proposal36")
    )
print(result)
```

The editor uses canonical channel order, short English requests and five fixed intents. Agreement can still produce a shared error. The reported confidence is the lower individual score and has no separate ensemble calibration.
