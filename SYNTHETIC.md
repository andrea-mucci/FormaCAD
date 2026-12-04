# Expanded synthetic design and edit pilot

The [generator](cadbench/synthetic_parts.py) produces editable parts, geometry references, two controlled edits per part and complete CadQuery targets. All templates were written for this project. No community programs, source solids or model-generated code enter this generator.

## What changed

The original five families and their splits are preserved. Five additional families exercise different geometry and editing behavior.

| New family | CadQuery construction | Separate geometric reference | Proposed split |
|---|---|---|---|
| Rounded plate | Four vertical fillets and a rectangular array of four through holes | Union of rectangular strips and corner cylinders with four individual cutters | Train |
| Quarter ring | Partial revolution of a rectangular section | Hollow cylinder clipped to the positive XY quadrant | Train |
| Arch | Extrusion of a three-point semicircular profile with a through hole | Union of a box and half cylinder with a cylindrical subtraction | Train |
| Pedestal | Ruled loft through three circular sections | Two coaxial conical frusta joined at the middle section | Validation |
| Tray | Inward shell with an open top | Outer box minus an offset internal box | Test |

The [original pilot](COMMUNITY.md) supplied frames, flanges and bridges for training, recessed blocks for validation and rails for testing. Each nominal example gets one width or diameter change and a separate change to a secondary dimension. Both edits start from the same nominal program. Relationships stay explicit, such as the arch center tracking half the width, or one plate dimension controlling both fillet radius and hole diameter.

## Measured pilot

Seed 73 produces 12 nominal examples per family. There are 120 designs, 240 edits and 360 complete prompt and program pairs. The split sizes are 216 train rows, 72 validation rows and 72 test rows. Keep all variants of a family together. The first 180 rows are byte-identical to the original pilot, so use this collection on its own.

The [summary](results/phase1-pilot/synthetic.json) pins the [pair file](results/phase1-pilot/synthetic-pairs.jsonl) by SHA-256. The generator publishes the file only after the following checks pass.

1. Each of the 360 reference solids is valid, contains one solid and agrees with an analytical volume formula within relative tolerance 1e-8.
2. Every original and edited target program matches its reference after static import and reconstruction. The generator also executes its own in-memory templates with internally sampled numeric inputs through CadQuery and compares the actual result against the same reference. Only project-authored templates enter this execution step. Never substitute downloaded scripts or untrusted model output.
3. The standard reconstruction pipeline passes 960 checks. It creates editable FreeCAD documents and CadQuery exports. Both formats reimport successfully for all 120 designs across all three states, giving 720 replay comparisons.

### A failed loft and its correction

The first reconstruction run passed 119 of 120 designs. Pedestal 103 failed in the CadQuery reconstruction when its three sections described a single straight cone. The radii were 20, 10 and 5 mm at heights 0, 18 and 27 mm. The two taper slopes coincided and OCCT reported disconnected curves during reconstruction.

The generator now increases the base diameter by 2 mm when either the nominal radius or its planned edit would produce equal slopes. The independent width edit adds 3 mm to an even diameter and cannot give equality here. This keeps both intended sections distinct. The corrected pedestal starts at 42 mm diameter. Only its three validation rows changed.

For the reported run, all references were regenerated. We retained 119 passing reconstruction records after matching the exact input specifications, source hashes and each reference hash, then rebuilt the corrected pedestal. All reimports and target checks ran on the final set. A fresh invocation rebuilds every design.

A separate [audit](results/phase1-pilot/synthetic-audit.json) checks the original prefix, splits, target uniqueness and geometric duplicates in the same coordinates. It filters pairs by bounding box before comparing candidates. All 360 target programs and placed reference shapes are distinct under these checks. Similar designs under scaling, translation or rotation can remain related.

These checks share OCCT, and ten templates provide limited diversity. Two edits per part give evidence at particular parameter values. They establish neither robust behavior under arbitrary edits nor physical printability. Every raw row retains `training_approved: false`. Any admission to a local experiment must be scoped separately to reviewed data and split assignments.

## Reproduction

Follow [environment setup](README.md) and choose fresh output directories. The commands run locally on CPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
$py -m cadbench.synthetic_parts --output runs/expanded --seed 73 --per-family 12 --jobs 3
$py scripts/check-synthetic.py runs/expanded
$py scripts/package-synthetic.py runs/expanded runs/expanded-examples
(cd runs/expanded-examples && sha256sum --quiet -c SHA256SUMS)
$py -m unittest tests.test_synthetic_parts tests.test_community
```

For the five-family dataset add `--original` to the generator and use a new output directory. The archive includes all three proposed split files and a linked example index. In FreeCAD, edit the Dimensions properties and recompute. Each example's native.json maps the controls and lists the edits. STEP files preserve the nominal and edited geometry for inspection.
