# FormaCAD Gen-30

Gen-30 adds editable curved tube recovery to the reconstruction pipeline. Two experiments address other failure modes. A topology ranker can change the coarse shape before refinement. A multimodal transformer estimates a fluted design and interprets an edit. These models have separate checkpoints and different supported shape families.

| Task | Entry point |
|---|---|
| Recover and edit a curved arc or loop | Instructions below |
| Compare coarse topology choices | [Topology training and evaluation](TOPO30.md) |
| Infer fluted designs and edit channels | [Joint transformer](JOINT30.md) |
| Generate curved bridges and review external scans | [Dataset expansion](INTAKE30.md) |

## Try a reconstruction

Use the [project environment](GEN28.md). The following CPU example trains the 4,532-parameter tube network from scratch and creates a tilted synthetic input. Use fresh output paths. Keep local inputs, results and checkpoints outside version control.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=runs/demo30
python -m cadbench.generate30 train "$d/tube.pt"
python -c 'import json; from cadbench.sweeps29 import recipe; print(json.dumps(recipe(0,True)))' > "$d/example.json"
python -m cadbench.sweeps29 export "$d/example.json" "$d/input"
python -m cadbench.generate30 tube "$d/input/part.stl" --tube "$d/tube.pt" --output "$d/fit"
cat "$d/fit/decision.json"
cp "$d/fit/recipe.json" "$d/edited.json"
# Change thickness_ratio in edited.json, then rebuild.
python -m cadbench.generate30 rebuild "$d/edited.json" "$d/edited.step"
```

Mesh input accepts closed, oriented STL or triangulated OBJ in millimetres under the project mesh limits. Confirm units before importing. A registered NPZ is also accepted. The specialist reads points_mm and outward normals. Full generation also needs the three depth maps, masks, center and pitch described in [Gen-29](GEN29.md).

To use the existing five-network reconstruction stack first, set the five weights in the Gen-29 guide and run the following command. Gen-30 keeps every accepted Gen-29 solid. It tries the tube fit only on abstentions. The combined reconstruction path has 150,312 learned parameters. This count excludes optional models.

```sh
python -m cadbench.generate30 generate "$d/input/observations.npz" "${weights[@]}" \
  --tube "$d/tube.pt" --curve-timeout 240 --output "$d/full"
```

Add `--ranker "$RANKER"` to request an additional independently screened ranked-preview.stl with the matching field checkpoint. It can change connectivity and cannot change the editable STEP decision. A failed preview screen withholds that preview. Use --no-preview to skip both previews. Read decision.json before taking any output forward.

## What the fitter learns

1. Estimate a local cylindrical frame from the surface. When two sufficiently populated groups of cap normals are available, their planes constrain the center and direction. Otherwise use principal directions and a projected circle fit.
2. Measure sinusoidal variation of radius, axial position and cross-sectional spread at one through six waves. A shared network scores each frequency and initializes thickness, aspect and taper. Training uses 768 one-to-three-wave recipes, cross entropy on frequency and squared dimension error over 70 epochs.
3. Refine the two leading hypotheses with bounded robust nonlinear least squares. Fit the pose, centerline radius, bend, phase, thickness, aspect and taper. Infer the open arc from the largest angular gap. Gaps below 0.24 radians are treated as closed. A narrow opening or missing observations can therefore change inferred topology.
4. Interpolate 49 elliptical stations with a cubic B-spline surface. Close the seam or add planar caps. Verify a single valid solid, positive volume, tunnel count and agreement after STEP reimport. Reject a median radial residual of 9% or more of nominal tube radius. Apply the Gen-29 surface screen using point extents and require at least 90% coverage in both directions and 90% normal agreement.
5. Keep the JSON recipe with the STEP file. Its center and radius are in millimetres. Rotation is a rotation vector in radians. Phase is in radians and angle_deg sets arc extent. At zero taper, the radial semi-axis equals radius_mm times thickness_ratio. Aspect scales the axial semi-axis. Increasing thickness_ratio changes both. These recovered dimensions describe an approximation. Original constraints, construction order, printability and design intent remain unknown.

## Reproduce the comparisons

```sh
python -m cadbench.benchmark30 --tube "$d/tube.pt" --output "$d/old"
python -m cadbench.benchmark30 --tube "$d/tube.pt" --ring --output "$d/rings"
python -m cadbench.benchmark30 --tube "$d/tube.pt" --start 128 --count 24 --output "$d/shift"
python -m cadbench.stress30 --tube "$d/tube.pt" --output "$d/stress"
python -m cadbench.view30 "$d/old" "$d/view" 0 1 2 3
python -m cadbench.benchmark30 --tube "$d/tube.pt" --root "$RELEASE" --baseline "$CAD29" --output "$d/replay"
```

Open examples.html in the viewer output to compare the source, reopened fit and a rebuilt edit with 25% larger cross-sectional dimensions. The last benchmark requires a private, matching Gen-29 release and completed CAD benchmark. It verifies the index, project identities and cached case files, keeps accepted choices and evaluates the new fallback on the remaining projects. It avoids rerunning unchanged upstream inference.

The synthetic comparison starts with an empty candidate list, as in the Gen-29 isolated recovery study. The analytic control retries Gen-29 fits. The geometry control ranks frequencies by measured axial amplitude and initializes fixed dimensions. Both tube methods use the same two-candidate optimization and acceptance checks. The fallback retains accepted analytic fits. Mean overlap across all cases counts abstentions as zero. Returned-only overlap uses 96 scanlines per axis on the reopened solid. Small differences can reflect tessellation and integration error.

The first 12 sweeps were previously examined. The additional 24 use separate four-to-five-wave examples from the same generator. The stress study perturbs points by Gaussian noise with standard deviation 0.1% of maximum extent and normal coordinates by 0.04 before renormalization. Its bridge controls have four or five tunnels and should be rejected. None of these synthetic scores establishes performance on arbitrary sculptures.

## Check what learning contributes

```sh
python -m cadbench.rank30 --tube "$d/tube.pt" --output "$d/ranking.json"
python -m cadbench.topo30_data bridge --count 12 --weights "$FIELD28" --output "$d/bridges"
python -m cadbench.topo30_eval "$d/bridges" --weights "$FIELD28" --ranker "$RANKER" --output "$d/bridge-results"
```

The ranking study uses all 256 higher-wave examples, including the smaller reconstruction subsets. Before refinement, the learned model ranked the correct frequency first on 254 designs, compared with 238 for the geometry control. The two-candidate search narrowed this difference to 255 versus 250. Dimension errors in the ranking report use the true frequency to isolate initialization quality. Their order is thickness ratio, aspect and taper. This diagnostic does not use STEP output.

The bridge comparison deliberately applies a ranker trained on other shapes. Check both overlap and exact grid topology. Four or five physical tunnels can rasterize differently at the evaluation resolution.

## Reconstruction results

The [synthetic results](results/gen30/recovery.json) separate candidate coverage from fit quality. Percentages below average volume overlap over returned solids.

| Suite | Gen-29 analytic recovery | Gen-30 fallback | Tube network and fit alone | Geometry fit alone |
|---|---:|---:|---:|---:|
| 12 repeated varying sweeps | 1 at 68.80% | 12 at 95.86% | 12 at 98.34% | 12 at 98.34% |
| 24 additional varying sweeps | 1 at 47.84% | 24 at 96.18% | 24 at 98.28% | 24 at 98.28% |
| 12 circular rings | 12 at 98.75% | 12 at 98.75% | 0 | 4 at 95.48% |

Every returned solid in these comparisons had the expected tunnel count. The tube specialist also recovered all 12 noisy sweeps at 96.99% overlap and declined all 12 bridge controls. The new editable representation and geometric optimization explain most of the gain on these examples. Both initializers reached nearly identical final overlap. Keeping the incumbent preserved one weak analytic result in each varying suite. A future selector should compare competing supported fits on independent observations before replacing an existing solid.

For general use, start with the full generation command. The specialist alone can miss simple rings. Keep topology correction optional and review the ranked preview alongside the original. The joint editor is a separate experiment for fluted designs. It still needs independent human wording and a wider range of real shapes before automatic edits can be trusted.

On 12 unseen bridge designs, exact grid topology rose from 3 to 5 with either learned correction or fixed smoothing. Mean occupancy overlap was 95.15% for Gen-29, 95.13% for learned correction and 94.93% for fixed smoothing. These are field predictions on the same bridge controls that the editable tube fitter correctly declined.
