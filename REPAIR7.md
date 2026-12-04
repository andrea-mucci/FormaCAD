# Review a geometry repair

A requested edit can invalidate an otherwise useful design. For example, reducing the pitch of a row of windows can merge the cuts. The [repair tool](cadbench/repair7.py) searches only the dimensions and alternative values you explicitly allow. It checks the complete solid and preserves the editable construction, including linked expressions. Every suggestion requires review.

## Try a failed stress edit

Use the [local environment](README.md#run-locally) and fresh output directories. This example starts from the Gen-6 pattern proposal so it also works without the Gen-7 generator.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
prompt=$("$py" -c 'from cadbench.example6 import PATTERN; print(PATTERN)')
"$py" -m cadbench.cad_request propose "$prompt" --mode gen6 --output runs/before-repair
"$py" -m cadbench.repair7 runs/before-repair/proposal.json --stress \
    --allow '{"pitch_y":{"min":11.5,"max":14,"step":0.5}}' --output runs/repair
```

The actual request has 16 mm pitch. Its learned stress test tries 11.2 mm, which overlaps the 12 mm windows. At 12 mm the edges still touch. The first acceptable pitch on this grid is **12.5 mm**. The source proposal stays at 16 mm.

Read `runs/repair/report.json` for the original, the hypothetical starting point, attempted changes, rejection reasons, changed dependent coordinates and verified volumes. With `--stress`, the entire hypothetical edit defines the starting point. Resolve blocking alternatives before this step. For an ordinary design, omit `--stress` and supply a unified request JSON with parameters and features, such as a reviewed request you have edited. The Python APIs are `suggest(request, allowed)` and `suggest_stress(proposal, allowed)`.

If you accept the suggestion, export it explicitly with [FreeCAD installed](FREECAD.md).

```sh
"$py" -m cadbench.unified_geometry runs/repair/suggestion.json --output runs/repaired-part
```

## What can change

* List independent drivers by name. Supply candidate values such as `{"width":[64,68],"depth":[44,48]}` or a stepped grid in the driver's native units. Grid values start at the minimum and stop before exceeding the maximum. The original value is always an option. Use `{}` to check the input alone.
* All other independent drivers, operations, constraints, feature references and requested edit probes stay fixed. Changing a shared driver can move several features or alter linked sizes. The report lists these effects on named parameters. Check position and fit before accepting.
* Search covers up to 256 combinations including the original. It prefers fewer changed drivers, then the smallest sum of movements divided by the largest allowed movement for each driver. Names and numeric values break ties. Search stops at the first verified result. A narrow grid can miss a feasible repair.
* The compiler filters candidates with profile separation, attachment, finish and dimension guards. For each surviving nominal design and each supplied edit, the tool builds the graph and a separate CadQuery reference with an analytic volume check. Both use OCCT. It checks solid validity and agreement using the project's [shape comparison](cadbench/design.py). Conservative envelopes can reject feasible designs. Kernel failures and inconclusive comparisons cannot qualify a suggestion.
* `valid` leaves the starting design alone. `suggested` adds a separate `suggestion.json`. `unresolved` means no tested state passed. Inspect failures for unsupported input or kernel problems before changing dimensions. These checks cover the tested states only. They give no guarantee of printability, functional fit or structural strength.

Repair uses deterministic search. The earlier learned model can select the hypothetical edit. No model weights are updated, and ordinary inference cannot quietly relax a dimension.

## Measured results

The [benchmark](cadbench/repair7_eval.py) and [case records](results/gen7/repair7.json) separate two synthetic experiments.

| Development checks | Result |
|---|---:|
| First ranked one-driver trial | 1/24 repairs |
| All one-driver choices | 16/24 repairs |
| Full grid, including coordinated edits | 24/24 repairs |
| Repaired nominal and edited solids verified | 48/48 |
| Valid requests unchanged | 4/4 |
| Locked failures left unresolved | 4/4 |

These constructed examples use four variants each of linked holes, attached bore edits, inclined exits, chamfer interference, two breached edges and counterbore floor plus mouth failures. Expected deltas are specified from the dimensions. The two baselines use prefixes of the same ranked trials. Eight cases deliberately require two changes. These counts describe coverage of the chosen mechanisms.

The second experiment replays the archived [Gen-6 learned stress choices](FEEDBACK6.md) on 36 earlier grids. Only the stressed driver can change, by ±5%, ±10% or ±15% of its stressed value. Returning to the original nominal value is excluded. Of 32 failing edits, **16 received verified alternatives** and 16 remained unresolved. All four passing edits stayed unchanged. These earlier grids have no additional edit probes. This result measures recovery under a fixed allowance, independently of language parsing.

```sh
"$py" -m unittest discover -s tests -p test_repair7.py
"$py" -m cadbench.repair7_eval > runs/repair7-check.json
cmp runs/repair7-check.json results/gen7/repair7.json
```
