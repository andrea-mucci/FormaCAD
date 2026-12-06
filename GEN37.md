# FormaCAD Gen-37

[Joint training](JOINT37.md) · [Partial observations](FIELD37.md) · [Editable organic solids](ORGANIC37.md) · [Roadmap](ROADMAP34.md)

Gen-37 connects learned reconstruction to editable outputs in two ways. For fluted parts, a shared transformer estimates geometry and interprets channel edits. For less regular objects, a separate occupancy network estimates material from oriented points and available depth views. The resulting field can be converted to an editable faceted solid. A complete source mesh can also enter the converter directly.

## Choose the input you have

| Input | Entry point under cadbench | Output and limits |
|---|---|---|
| Registered fluted part and short English request | joint37_generate | Review a predicted recipe, then edit channels. The family and order of channels are constrained |
| Registered points with outward normals, optional depth images | field37 followed by organic37_capture | Material probabilities, then a candidate recipe and STEP when the conversion checks pass |
| Complete closed mesh | organic37 | Reduced faceted solid with height, waist, taper and twist controls. This route sees the entire surface |
| Aligned feature measurements across controlled edits | [recover36](GEN36.md) | Recover affine dimension relationships with known drivers and feature identities |

For a partial capture, follow the [registration conventions](FIELD37.md) and run both stages in a private working directory.

```sh
umask 077
p=.venv/bin/python
"$p" -m cadbench.field37 --weights "$MODEL" --observations "$CAPTURE" \
  --side 32 --output runs/field37.npz
"$p" -m cadbench.organic37_capture runs/field37.npz --output runs/proposal37
"$p" -m cadbench.organic37 runs/proposal37/recipe.json --height 1.1 --output runs/taller37
```

Keep the recipe alongside the STEP solid. Editing regenerates a new solid from the recipe. The faceted route does not infer the original sketches, constraints or smooth surface history. Check units, wall thickness, openings and protected dimensions against source evidence. Reopening a valid solid cannot detect an opening already lost during prediction.

## Training and evaluation

* **Shared transformer.** Rebuild the procedural corpus, expand it by 1,024 training designs and train both seeds end to end on 3,328 designs with clean and degraded observations. The curriculum grows from 230 to 398 synthetic phrases. The [joint study](JOINT37.md) gives matched comparisons with Gen-36, including cases where asking a question was necessary.
* **Real geometry.** Screen source rights, project identities, mesh similarity and geometry before deriving any training observations. Keep compatible license groups separate. Compare a frozen synthetic baseline, adaptation on earlier releases and adaptation on the expanded pool. Evaluate with the same camera masks and point corruptions. Freeze the models before scoring new projects. Keep fresh evaluations separate from historical development cases.
* **Editable conversion.** Compare proposed and existing solids under the same acquisition conditions. Report abstentions, overlap, tunnel counts, surface agreement and edit replay. Full-mesh conversion and sparse prediction have different information budgets. A gain on one cannot be attributed to the other.
* **Privacy.** Keep all inventories, provenance evidence, credits, human responses, observations, trained weights, generated CAD and real evaluations local. Public documentation reports procedural results. This milestone adds no human-authored examples. Retain author consent and split assignments for future language studies.

The shared transformer has 1,230,941 parameters per seed. The 6,657-parameter occupancy model and the earlier execution planner use separate weights. A single model spanning arbitrary CAD programs, tool calls, organic reconstruction and conversation remains a development goal.

## Regression checks

The local suite passed 1,226 tests. The native benchmark rebuilt 90 states across 18 fixtures. The Gen-36 study recovered all 96 held-out designs after replay, checked 288 edit responses and verified 128 native states. The audit checked 256 artifact hashes. Both fixed and learned planners handled all 29 live tasks each. All guarded policies passed 1,200 simulated jobs and the 2,016 tool combinations, including the outage replay. One learned seed still needed the feasibility guard on one simulated first choice.

Use the commands in [Gen-34](GEN34.md), [Gen-35](GEN35.md) and [Gen-36](GEN36.md) for those regressions. Run the Python test suite from the repository root with the CAD runtimes installed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -t .
ruff check cadbench tests
```

## Next experiments

Prioritize topology supervision on missing views and measure when another view resolves an uncertain opening. Train a shared representation on compatible real observations and procedural edit histories while retaining exact numeric constraints in the CAD compiler. Add creator-held-out paired edits, smooth surfaces, attachment-plane and parent-reference prediction. Continue comparing unassisted predictions, guarded proposals and verified edits. Keep simulation and slicing as independent sources of feedback as those tools come online.
