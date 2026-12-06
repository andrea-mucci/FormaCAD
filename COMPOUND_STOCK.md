# Editable stock with repeated bores

The kernel accepts explicit dimensions in millimetres. It has no learned detector for these programs. A user must supply or review the layout. Do not pass a multi-bore scan to the single-bore estimator and assume the result captures every feature.

From the project root, with the project environment activated, run the following commands. Set `PRIVATE` to an existing private directory outside the checkout. Choose a fresh output folder for each export.

```sh
python -m formacad.kernel.compound_stock example > "${PRIVATE:?}/example.json"
python -m formacad.kernel.compound_stock export "$PRIVATE/example.json" "$PRIVATE/review"
python -m formacad.kernel.compound_stock stress
```

Keep the JSON as the editable source. STEP carries the resulting solid. A successful export writes a verification record after reopening STEP. Discard any incomplete export.

## Program and edits

Version `formacad.compound-stock.v1` describes upright box or cylindrical stock. The world centre is the stock midpoint. Width, length and height span X, Y and Z. A cylinder uses equal X and Y spans. Each named group has one diameter, one depth, an optional counterbore (use JSON null for none), and a list of XY offsets from the stock centre. Cuts start at the top and extend down. A numeric depth leaves a flat floor. The string `through` follows changes in stock height. Counterbore depth is measured from the same top face.

For example, after loading the example as `program`, rebuild both holes in the pair with a common pilot diameter. The original stays unchanged.

```python
from formacad.kernel import compound_stock

updated = compound_stock.edit(program, height=35, groups={"pair": {"diameter": 8}})
review_solid = compound_stock.build(updated)
```

The guard rejects unknown fields, invalid dimensions, overlapping cuts, missing shoulders and breached walls or blind floors. It allows up to 32 cuts with a minimum geometric separation of 0.01 mm. This guard does not establish manufacturability, strength, fit or printer tolerance. Intersecting features, angled axes, tapers and curved stock other than cylinders remain outside the schema.

## Kernel verification

The stress command uses seeds 450000 through 450071. Each design has three offset cuts including two linked counterbores. It varies stock type, position, dimensions and blind versus through states. Each paired edit raises stock height by 5 mm and sets both pilot diameters to 8 mm. Temporary files are discarded. Any failed attempt makes the command exit unsuccessfully.

**STEP round-trip** passed 144 of 144 exports, including originals and edits across 72 designs. No attempts failed. The maximum absolute coordinate discrepancy across stock and cylindrical face bounds was below 6 × 10⁻¹¹ mm against the nominal program. The acceptance threshold was 10⁻⁶ mm. Checks also require one valid solid and shell, expected genus, one-to-one cylindrical wall matching and analytic volume agreement. These checks are specific to the restricted grammar. The result measures kernel consistency only. It gives no estimate of reconstruction accuracy or physical tolerances.
