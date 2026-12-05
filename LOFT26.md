# Continuous section lofts

Gen-26 can replace a run of stacked extrusions with a continuous wall through its measured section midpoints. The input is a checked polygon recipe in millimetres. Its section heights can be uneven. The loft candidate uses geometry alone. The generator separately ranks the reopened candidates against its predicted material field.

## Convert, edit and replay

Use the same Python environment as the Gen-25 generator. Supply the expected tunnel count of the checked polygon solid on conversion. This example assumes one through opening. Use a fresh output directory each time.

```sh
umask 077
python -m cadbench.loft26 runs/polygon/recipe.json --genus 1 --output runs/loft
cp runs/loft/recipe.json runs/edit.json
# Edit section coordinates or levels in runs/edit.json.
python -m cadbench.loft26 runs/edit.json --output runs/rebuilt
```

The output contains the editable recipe, a STEP solid and a checks report. The recipe stores `levels_mm` in increasing order, one layer per interval, the expected genus and the schema version. Each region contains one counterclockwise outer ring and zero or more counterclockwise openings. Keep every loop simple and separated from its neighbours. Changing the heights also changes the interpolation. Review the resulting solid, especially around narrow walls and abrupt changes.

## Surface construction

- Each perimeter contributes 20 equally spaced samples. A cyclic linear solve produces periodic cubic B-spline poles that interpolate those samples.
- Cyclic shifts minimize squared pole displacement between adjacent layers. A minimum-cost assignment pairs compatible regions and their holes across layers. A change in region count or in the distribution of openings starts another run.
- Within a run, each pole follows a shape-preserving cubic Hermite interpolant through the physical midpoint heights. The end profiles extend to the run boundaries. Open CASCADE constructs one bicubic surface per wall. Adjacent runs meet across planar joins that can retain ledges or branch changes.
- The interpolation is geometric. It can round sharp edges, miss small details and pair similar branches incorrectly. Runs can have discontinuities at their joins.

## Checks and limits

The builder checks the input polygons and limits the total number of rings to 48. It sews each piece, fuses the result and requires one valid solid with one shell and the requested genus. It reopens STEP and repeats those checks. It welds numerically coincident tessellation vertices within the smaller of 0.0000001 mm and one billionth of the largest span. Collapsed triangles, unmatched directed edges and duplicated edges cause refusal.

The expected volume comes from integrating signed cubic ring areas along height. Four Gauss points per height span integrate the degree-six area polynomial. The reopened tessellation must agree within 0.5%. Section probes near one quarter, one half and three quarters of each layer check region and hole counts. These sampled tests leave local intersections, absolute dimensions and printability for review. If conversion fails, keep the original polygon candidate for inspection.

## Offline comparison

```sh
python -m cadbench.view26 --root runs/demo26 --output runs/examples26.html
```

Use a synthetic Gen-26 benchmark directory containing all four examples. The self-contained page compares the reference, Gen-25 and Gen-26. Select the adaptive sections or continuous loft in the right panel to inspect alternatives. Drag to rotate, or switch to a horizontal section and move the cutting plane. Missing candidates remain visible as empty panels.
