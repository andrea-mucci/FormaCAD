# Requesting another view under irregular occlusion

## Frozen comparison

The [release](formacad/data/occlusion.py) adds **192 evaluation-only synthetic designs with 480 cuts**. The release fixes programs, masks and condition names before scoring. A profile check excludes collisions with the three preceding compound releases, compound fixtures, layout transfer and the previous motion panel. The local manifest binds the captures. This tests new observations within a familiar family. Similar shapes remain possible. Keep all designs and their alternatives together and out of training.

OCCT builds and tessellates each upright square or cylindrical stock. Two or three vertical cuts use a rotated layout. Six orthographic views share a perturbed frame with 0.2 mm translation and 0.5 degree rotation. Automatic framing uses the whole solid. Rays have 5% dropout and 0.10 mm depth noise. Four balanced groups of 48 add no outage, a two-lobed patch, a wavy band, or a patch and band on opposite axial views. Mask placement is independent of the cuts. These masks simulate absent returns. They do not reproduce a physical sensor.

Each requested action replaces exactly one axial image with fresh noise and dropout. Four paired conditions cross clearance of that image's outage with additional rigid motion. Persistent outages reuse the same image coordinates. Motion rerenders the geometry with a 2 mm lateral displacement and a signed two-degree rotation around the camera axis. The other five images stay unchanged. This stress test deliberately uses the replacement without a registration gate. A blocked replacement in a separate screening study would need another observation.

## Policies and scoring

The [study](formacad/eval/occlusion.py) freezes the [request model](RECAPTURE.md), both [cut classifiers and their controls](VISIBILITY.md). Decisions use initial rays only. Each policy makes the same choices in all four conditions. The learned policy sets the total number of repeats. Both offline controls receive that budget. Ties retain panel order.

* **Learned** predicts gain from replacing the axial image with the larger empty-scanline gap. A tie favors the upper image.
* **Upper first** freezes the previously exploratory rule. Prioritize positive upper gaps, then rank remaining cases by gap severity. Repeat the side selected by the original direction rule.
* **Patch** counts 5×5 neighborhoods where at least 13 pixels are missing and supported from the opposite side. Choose the side with the higher count, favoring upper on ties, and rank by that count. This deterministic comparator was specified before scoring.

A success requires every detected region matched one-to-one within 2 mm of the reference XY position, with every through and counterbore flag correct. Missing, extra, unissued and misplaced predictions count as failures. It does not test exact dimensions or operator intent. Every column shares images across all six predictors. Rows e and f pool two fits over the same designs. Paired percentile intervals resample designs 10,000 times, retaining fits together and conditioning on the chosen actions. Intervals are descriptive with no adjustment for multiple comparisons. The private summary includes confidence versus coverage, matched genus, missing predictions, transitions and paired comparisons.

## Results

Each active policy requested 75 extra images across 192 designs. The learned policy requested 60 upper images, upper first requested 48 and patch requested 39. Initial scores apply unchanged in every condition. Each number counts complete successes.

### Cleared outage and aligned repeat

| Rung | Initial | Learned | Upper first | Patch |
|---|---:|---:|---:|---:|
| a · Modal training signature | 5/192 | 5/192 | 5/192 | 5/192 |
| b · Footprint radius and rear mask | 77/192 | 104/192 | 111/192 | 107/192 |
| c · Nearest training regions | 121/192 | 151/192 | 160/192 | 151/192 |
| d · Depth solver | 117/192 | 150/192 | 157/192 | 148/192 |
| e · Raw network on detected regions | 244/384 | 304/384 | 322/384 | 304/384 |
| f · After solver with learned tie-break | 236/384 | 304/384 | 316/384 | 298/384 |

### Persistent outage and aligned repeat

| Rung | Initial | Learned | Upper first | Patch |
|---|---:|---:|---:|---:|
| a · Modal training signature | 5/192 | 5/192 | 5/192 | 5/192 |
| b · Footprint radius and rear mask | 77/192 | 76/192 | 77/192 | 77/192 |
| c · Nearest training regions | 121/192 | 120/192 | 121/192 | 120/192 |
| d · Depth solver | 117/192 | 116/192 | 117/192 | 116/192 |
| e · Raw network on detected regions | 244/384 | 242/384 | 244/384 | 242/384 |
| f · After solver with learned tie-break | 236/384 | 236/384 | 236/384 | 234/384 |

### Cleared outage and moving repeat

| Rung | Initial | Learned | Upper first | Patch |
|---|---:|---:|---:|---:|
| a · Modal training signature | 5/192 | 2/192 | 4/192 | 4/192 |
| b · Footprint radius and rear mask | 77/192 | 81/192 | 92/192 | 92/192 |
| c · Nearest training regions | 121/192 | 109/192 | 125/192 | 122/192 |
| d · Depth solver | 117/192 | 108/192 | 123/192 | 120/192 |
| e · Raw network on detected regions | 244/384 | 218/384 | 252/384 | 246/384 |
| f · After solver with learned tie-break | 236/384 | 218/384 | 248/384 | 242/384 |

### Persistent outage and moving repeat

| Rung | Initial | Learned | Upper first | Patch |
|---|---:|---:|---:|---:|
| a · Modal training signature | 5/192 | 2/192 | 4/192 | 4/192 |
| b · Footprint radius and rear mask | 77/192 | 66/192 | 72/192 | 71/192 |
| c · Nearest training regions | 121/192 | 100/192 | 111/192 | 111/192 |
| d · Depth solver | 117/192 | 96/192 | 107/192 | 107/192 |
| e · Raw network on detected regions | 244/384 | 200/384 | 224/384 | 224/384 |
| f · After solver with learned tie-break | 236/384 | 194/384 | 216/384 | 216/384 |

**Raw network.** With cleared, registered repeats, upper first improved over the learned policy by 4.69 percentage points, with a paired 95% interval of +0.52 to +9.38. This reverses the small exploratory lead for learned requests on the previous strip panel. Each fit recovered 39 designs and lost none under upper first. Learned requests recovered 31 and lost one. At 50% confidence-ranked coverage, error was 10.94% for upper first and 8.85% for learned requests. More complete successes across the whole panel do not guarantee lower risk at a particular coverage.

**Raw network compared with retrieval.** Both fits beat the radius and depth rules throughout. They tied retrieval under learned requests with motion and led it by just one design per fit elsewhere. For the clear upper-first comparison the paired interval for the gain spans zero to +1.56 points. These results give no reliable advantage over retrieval.

**Raw network under motion.** With persistent gaps and motion, each fit lost 22 previously correct designs under learned requests. Even upper first lost ten. No policy recovered a design in this condition. Half-coverage error reached 35.42% under learned requests.

**After solver.** The depth rule with a learned tie-break reached 316/384 with clear upper-first repeats. It fell to 216/384 when both disruptions were present.

Use upper first as the offline acquisition baseline. Testing an online policy needs a separately calibrated budget and new captures. Keep retrieval, require independent registration and check whether missing regions actually cleared. No automatic edits are justified.

## Reproduction

Use the [locked CPU environment](REPRODUCTION.md). ORIGINAL, EXPANDED and REQUEST are the private study roots for compound, visibility and recapture respectively. PRIVATE is a fresh external output root. Replay recomputes every prediction, checks checkpoint and release bindings and compares all stored evidence and aggregates. Per-design records and checkpoints stay local.

```sh
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m formacad.data.occlusion "${PRIVATE:?}/data" --workers 3
set -- "${ORIGINAL:?}/data" "${EXPANDED:?}/data" "$EXPANDED/study" \
       "${REQUEST:?}/data" "$REQUEST/final/request.pt" "$PRIVATE/data" "$PRIVATE/study"
python -m formacad.eval.occlusion "$@"
python -m formacad.eval.occlusion "$@" --verify
python -m unittest discover -s tests -p test_occlusion.py
```

## Plan a batch without weights

The [batch command](formacad/cli/plan_views.py) uses the same upper-first implementation as the comparison. Give it distinct initial six-view archives in a stable order and an explicit repeat count. It spends the full count, including zero-gap cases if the budget exceeds the detected gaps. Use a smaller count when appropriate. The output lists actions in input order. A review action leaves the original capture unchanged. Nothing is approved.

```sh
python -m formacad.cli.plan_views --budget 1 "$FIRST" "$SECOND"
python -m formacad.cli.plan_views --budget 1 "$FIRST" "$SECOND" \
  --index 2 --replacement "$UPDATED" --fixture "$FIXTURE"
```

The second example assumes the second capture was selected. Supply the same ordered batch, budget and one-based position. It recomputes the plan and applies the [registration screen](REGISTRATION.md). This is a fixed-batch rule. Its benefit depends on obtaining a usable replacement. For a reviewed edit, carry the original and replacement evidence into the [edit command](VERIFIED_EDIT.md).
