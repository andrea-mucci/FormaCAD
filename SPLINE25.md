# Gen-25 editable section splines

The spline model refines a registered stack of polygon sections using oriented
surface samples. It generates editable periodic cubic B-spline control points
for both outer contours and openings. Layers still have vertical sides and
flat transitions in Z. This can round intentional corners or miss small
details. Keep the polygon candidate available for comparison.

## Local workflow

Use the project Python environment with CadQuery, PyTorch, NumPy and SciPy.
Choose new output directories. All training examples here are synthetic.

```sh
umask 077
python -m cadbench.spline25_train --output runs/spline25
python -m cadbench.spline25 runs/polygon/recipe.json \
  --input runs/input.npz --weights runs/spline25/model.pt --output runs/smooth
python -m cadbench.spline25 runs/smooth/recipe.json --output runs/rebuilt
```

The middle command expects a sections23 polygon recipe and matching
`points_mm` and `normals` arrays (16 to 65,536 rows of three numbers).
Both need the same world frame, with outward normals. The Gen-25 generator
can also run this refinement after decoding observations.

The final command rebuilds an edited recipe without a checkpoint. Change
XY pole pairs in `layers` or strictly increasing heights in `levels_mm`.
Keep each loop counterclockwise, including holes. Omit a duplicate closing
pole. Poles guide the curve and generally lie off it. The stored
`offset_fraction` records the original prediction step. Replay uses the
saved poles directly. Preserve `expected_genus` to reject edits that change
the number of tunnels. A successful export contains the recipe, `part.step`
and `checks.json`. Treat all three as private when using private observations.

## Learning and evaluation

Each contour starts with 20 evenly spaced perimeter samples. At each sample,
the network sees 12 local descriptors including signed tangent-plane residuals
from up to 16 nearby oriented measurements, normal alignment, distances,
local bending and whether the contour represents a hole. Three circular
convolutions share weights around the seam. The output moves each control
point along its planar normal by up to 0.55 sample spacings.

Training uses the synthetic Gen-21 upright family, including blind and
through openings. Gen-24 decodes polygon sections from simulated observations.
Only supervision uses the source mesh directly. Each original sample gets
the closest source point at the layer midpoint on a boundary of the same
type (outer or hole). Different samples can match different boundaries.
The loss compares the corresponding spline knot position to this fixed
target using smooth L1 and penalizes abrupt changes in adjacent offsets.
At a knot the position is the weighted average of three consecutive poles
with weights 1/6, 4/6 and 1/6. Training uses 800 AdamW updates with batches
of 64 rings, learning rate 0.002 and seed 2505.

The [synthetic run](results/gen25/spline.json) used 3,537 trainable parameters.
Training shapes use angular harmonics 2, 4 and 6. The test split uses
independent seeds and harmonics 3 and 5. The comparison excludes failed
decodes, stacks over 32 rings and rings without nearby matching supervision
(mean distance over half a sample spacing or missing boundary type).
129 of 160 training designs supplied 2,253 rings. 32 of 40 test designs
supplied 556 rings.

| Test metric averaged over eligible knots | Uniform initial poles | Predicted poles |
| --- | ---: | ---: |
| Distance to fixed target in sample spacings | 0.09284 | 0.02180 |

This metric measures local placement before backtracking and CAD validation.
It excludes missing features and weights designs with more rings more heavily.
Evaluate full reconstruction coverage and overlap separately.

## Geometry checks

Inference accepts up to eight layers and 32 loops subject to the section
recipe limits. If predicted control polygons intersect or violate nesting,
it tries half, quarter and eighth steps. Only the first admissible polygon
set proceeds to CAD. OCCT constructs periodic cubic curves, splits edges
every two spans for numerical integration, extrudes each region and fuses
the layers. Three-point Gauss integration of each cubic span supplies an
independent signed area and therefore an expected volume.

The exporter requires a valid single solid and shell, the reference tunnel
count, and agreement within 0.5% between expected volume and the tessellated
volumes before and after STEP reopening. It also compares reopened kernel
volume to expected volume. A horizontal cut near each layer midpoint checks
the number of regions and the sorted counts of holes per region. Outputs
appear only after validation succeeds.

These checks preserve selected properties of the decoded reference. They
cannot establish the original object's topology, exact adjacency, dimensions,
wall thickness or printability. Review the result against the observations.
