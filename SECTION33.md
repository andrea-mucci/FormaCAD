# Registered cross sections in FormaCAD Gen-33

A thin floor can disappear from a silhouette. A section through the interior can reveal where a pocket ends. This optional reconstruction path uses **additional measurements**. Treat its benchmark as a mesh-assisted experiment. A photograph or the original three depth maps alone cannot supply these contours.

## Measurement budget

`section33.observe(tri)` simulates acquisition from one closed, consistently oriented triangle mesh in millimetres. It checks the mesh and examines its full surface to choose the scan axis and interval boundaries. These choices carry geometric information. The default records eight parallel sections on one axis, with nine boundary heights. Pass `axis="z"` to prescribe the axis or `count=4` to reduce the budget. Two through nine planes are supported.

For each candidate axis the simulator places three quadrature samples per triangle and weights them by projected area. It groups heights into 513 bins and keeps the strongest height in each bin. Starting at the two extremes, it repeatedly adds the boundary that most reduces weighted distance to the nearest boundary. When further splits have zero gain it bisects the widest interval. The axis with the lowest estimated residual wins. This approximation favors ledges and surfaces that would move far under extrusion. It can miss small openings.

The simulator traces one section near each interval midpoint, shifting slightly to avoid vertices. Each plane may contain up to 16 rings. The entire observation may contain up to 65,536 vertices. The estimator receives a JSON-compatible record with these fields.

| Field | Meaning |
| --- | --- |
| `schema` | `formacad.section33.v1` |
| `axis` | Integer 0, 1 or 2 for X, Y or Z |
| `levels_mm` | Strictly increasing absolute interval boundaries |
| `planes` | One record per interval, in order |
| `planes[i].height_mm` | Measured height strictly inside the interval |
| `planes[i].loops_mm` | Lists of absolute 2D points in YZ, ZX or XY respectively |

Supply simple disjoint rings with implicit closure, counterclockwise around material and clockwise around holes. Register all planes to the same coordinate system. For external observations the caller must establish registration, valid raw contours and correct units.

## Rebuild and edit

Run this example from the repository in the project environment. The path must be fresh. Replace the synthetic observation with a measured record to run inference without a mesh.

```sh
umask 077
python - <<'PY'
from pathlib import Path
from cadbench import challenge32, edit32, organic16, region32, section33

folder = Path("runs/demo33-sections")
folder.mkdir(parents=True)
measurements = section33.observe(challenge32.fixture(2)[1], axis="z", count=2)
recipe = section33.infer(measurements)
organic16.write(folder / "recipe.json", recipe)
region32.export(recipe, folder / "part.step")
edited = edit32.propose(recipe, "increase layer 1 by 10%")
region32.export(edited, folder / "edited.step")
PY
```

Inference snaps nearby coordinates to a fine grid and allocates up to 480 polygon corners across all layers, with at most 64 per ring. It splits the chords with the largest deviations first. Repeated identical canonical rings share corner decisions so adjacent layer boundaries match. Nesting and winding must survive simplification. The [region recipe](REGION32.md) stores layer boundaries and editable loops. Changing one layer thickness translates subsequent layers and leaves their cross sections intact.

Export fuses the extrusions, checks validity and volume, then reopens the STEP and verifies that its tunnel count survives serialization. This checks consistency with the recipe. It cannot establish agreement with the original object. Features between planes may vanish, smoothly varying surfaces become steps and nearby contours can merge or disconnect between layers. Inspect the result before use. Keep measurements, recipes and STEP files private.
