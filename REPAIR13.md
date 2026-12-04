# Correcting two dimensions in one edit

A depth of 12 mm fails on a 10 mm plate when a pocket needs a floor. If 12 mm matters more than plate thickness, keep that depth fixed and let FormaCAD look for a thicker plate. If both dimensions can change, it can propose a smaller change to each.

## Try it

After [local setup](README.md#run-locally), create a reviewed example with a 10 mm plate and start a fresh conversation.

```sh
mkdir -p runs
.venv/bin/python -c 'import json; from cadbench.model11_data import target; print(json.dumps(target()))' > runs/example13.json
.venv/bin/python -m cadbench.chat13 --reviewed runs/example13.json --output runs/pocket13
```

Enter these lines in the conversation.

```
set pocket depth to 12 mm
/fields
/fit-pair thickness 0 4 0.5
```

The edit fails because the pocket would cut through the bottom. The search proposes a 12 mm pocket and 12.5 mm stock. The 0.5 mm floor is simply the first passing grid value. Decide whether that floor suits the actual part and manufacturing process. Inspect the listed changes, then use `/apply 1` only if you accept them. One `undo` restores the whole previous design and focus.

The syntax is `/fit-pair SECOND_FIELD PRIMARY_TOL SECOND_TOL STEP`. Use the exact name of a second independent parameter from `/fields`. Distances are in millimetres.

* The primary allowance is measured from the refused value. Set it to zero to keep the requested value.
* The secondary allowance is measured from the current accepted value. Set it to zero to search just the first dimension.
* Both axes use the same positive spacing. For example, `/fit-pair thickness 2 2 0.5` permits up to 2 mm on either axis. It can trade a shallower pocket for a smaller thickness increase.
* Use a grid with at least one step and at most 4,096 points including its center. The search excludes a return to the original primary value, even if the secondary value changes. No other independent parameter may change.

In Python, call `repair13.suggest(state, "thickness", 0, 4, 0.5)` after a refused, unambiguous numeric edit in a `dialog11` session. The returned report includes the failed target, rejection counts by cause, full verification attempts, and all nearest verified choices with their linked changes. Pass the report and a one-based selection to `repair13.apply(state, report, index)`. It checks the session digest, recomputes the report, validates the selected joint assignment again, and returns a new session. The transcript stores an explicit `set pair FIELD VALUE FIELD VALUE` command for replay. Typing that command directly also requests a checked joint edit.

## How verification works

The [solver](cadbench/repair13.py) orders points by squared Euclidean distance from the requested primary and original secondary values. Integer grid offsets keep ties exact. All points at the first successful distance are considered. Distances give both drivers equal weight and ignore motion of dependent fields. Inspect those fields separately.

The feature structure and links stay fixed. The solver reuses the compiler's symbolic [geometry checks](cadbench/design.py) at each visited point, including saved parameter overrides. For two circles it uses center distance. For a circle near a rectangular corner it measures distance to the nearest point of the rectangle. This avoids rejecting a diagonal clearance simply because two bounding boxes overlap. The existing compiler still uses conservative envelopes for some shapes, including slots.

Every survivor goes to the [full verifier](cadbench/repair7.py), which compiles the request afresh and compares the resulting solid against an independent construction for the nominal dimensions and every saved edit. A failed comparison never produces a suggestion. A kernel or comparison failure on the searched path suppresses the nearest certificate. The certificate covers only the allowed discrete grid under these compiler rules. An empty result leaves the conversation unchanged.

This deterministic search needs no new weights. Gen-12's learned ordering remains available through `/predict-fit` for its supported single-field cases. The paired search works on the centered, unmirrored plate features accepted by the conversation editor, including counterbores, countersinks, bored bosses and recessed bosses. It requires a reviewed graph, a uniquely resolved rejected edit and a user-selected second driver. It cannot infer which dimensions are negotiable, change topology or establish printability.

## Benchmark

The [recorded run](results/gen13/repair.json) uses generated designs and explicit parameter edits. It isolates geometry correction from language interpretation.

### Two adjustable dimensions

The [evaluator](cadbench/repair13_eval.py) tests 36 cases across 12 families with three allowance combinations. These include diagonal contact, linked dimensions, saved overrides, slots, stock edges and all four added feature types. The exhaustive reference independently enumerates every eligible point and uses the same full solid verifier. This checks search correctness under a shared geometry definition.

| Method | Cases with choices | Returned choices | Full verifier calls | Matched solid pairs |
|---|---:|---:|---:|---:|
| Single driver, same primary allowance | 19/36 | 20 | 130 | 24 |
| Two drivers, nearest first with reusable checks | 32/36 | 48 | 48 | 53 |
| Exhaustive two-driver reference, retaining nearest ties | 32/36 | 48 | 792 | 236 |

The paired search matched the reference in all 36 cases, including four empty grids and four cases with ties. The benchmark explicitly accepted and undid every one of the 48 returned choices. Allowing a second dimension rescued 13 cases. That gain comes from a larger permitted search space.

Full enumeration found a way to preserve the exact requested primary value on 14 grids. Only two had such a solution among the equal-weight nearest choices. **Use zero primary tolerance when preserving a requested dimension matters.**

Stopping after the first feasible distance reduced 792 points to 352. Reusable checks rejected 304 of those before fresh compilation. The other 48 passed full verification. A verifier call can end at an analytic constraint before constructing any solids. Matched solid pairs count successful nominal and saved comparisons. Counts exclude the initial failed target, acceptance, replay and undo. They do not measure elapsed time.

### Diagonal contact

The earlier 24 diagonal cases include 12 circle pairs and 12 window corners on five- to eight-feature plates. The rerun locks the second driver to compare the same single-axis grids across methods.

| Method | Exact nearest sets | Full verifier calls | Matched solid pairs |
|---|---:|---:|---:|
| Gen-11 nearest-first reference | 24/24 | 596 | 24 |
| Gen-12 learned order | 13/24 | 50 | 24 |
| Gen-13 reusable geometry checks | 24/24 | 24 | 24 |

Gen-13 screened 572 other points analytically. All three methods matched the same number of solid pairs. The gain over the learned order is in selecting the nearest verified value on these deliberately difficult examples. The test reuses known stress cases and provides no estimate of human preference or general CAD coverage.

## Reproduce

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m cadbench.repair13_eval --jobs 2 --out runs/repair13.json
.venv/bin/python -m unittest discover -s tests -p test_repair13.py
```
