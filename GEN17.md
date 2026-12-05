# FormaCAD Gen-17

Gen-17 adds a small neural retrieval model and a way to turn a reviewed match into an editable radial solid. The existing [plate and arch editor](GEN16.md) stays available. Use the project Python environment with PyTorch, NumPy and CadQuery. Run from the repository root. No account, paid GPU or downloaded community data is needed for the synthetic examples.

## From a description or surface to an editable solid

```sh
umask 077
python -m cadbench.form17 suggest --text "a tall twisted pear"
python -m cadbench.form17 build --profile pear --texture twisted \
  --width-mm 46 --height-mm 78 --output runs/pear17
python -m cadbench.form17 suggest --sample runs/pear17/surface.npz
python -m cadbench.form17 suggest --sample runs/pear17/surface.npz --weights weights/pose17.pt
python -m cadbench.form17 build --recipe runs/pear17/recipe.json \
  --height-mm 92 --relief 0.18 --output runs/pear17-edited
```

The first query embeds the words and ranks 54 generated surfaces using their points, normals and depth projections. The reverse query compares a trusted local surface array with 54 descriptions. Inspect the returned choices. Select the profile and texture explicitly and supply physical dimensions. The encoder discards absolute size. Ranking always returns neighbors for recognized queries, including out-of-family shapes. It cannot infer design history or interpret arbitrary instructions, negation or dimension constraints.

Each fresh output directory contains the editable JSON recipe, a STEP solid, an STL mesh, numeric surface arrays and a check report. Edit the recipe or override fields on the command line. Width sets the larger horizontal extent. Height sets the Z extent. Relief controls the amplitude of six lobes on fluted and twisted profiles. Phase rotates the lobes in radians. Sectors sets angular resolution from 16 through 96. Smooth profiles ignore relief and phase. The fixed vertical profile has nine interior rings. This representation produces faceted, filled solids. STEP carries geometry. Keep the recipe for subsequent edits. There is no recovered FreeCAD feature tree, hollowing, arbitrary sculpture generator or printability guarantee.

The builder checks the triangle surface, sews faces into an OCCT solid, reopens STEP and checks validity, volume and bounds. It rechecks topology, volume and dimensions after STL export. The [round-trip benchmark](results/gen17/forms.json) exercises all 54 combinations and increases each height by 25 percent. This measures the builder independently of neural retrieval.

```sh
python -m cadbench.form17_eval --output runs/forms17-evaluation
python -m unittest tests.test_form17 tests.test_gallery17
```

## Learning and evaluation

Read the [multimodal experiment](MULTI17.md) for training, checkpoints, known vocabulary, orientation tests and branch comparisons. Public weights learn from procedural examples only. The gallery shares the generator and attribute vocabulary with training. Even combinations withheld during training use familiar profiles. Evaluate orientation and real objects separately before interpreting synthetic scores. The plate transformer and relationship ranker are unchanged.

## Private collections and review

1. Keep originals, rights evidence and derived files in ignored local storage. Record source, creator, version, changes, scale uncertainty and the intended permissions for each input. Review embedded notices and upstream credits. Withhold conflicts even when a listing has a permissive label. Preserve attribution on derivatives.
2. Use the [3MF reader](ASSEMBLY17.md) for supported positive assemblies and the [surface pipeline](ORGANIC16.md) for reviewed mesh inventories. Do not execute downloaded code. Retain rejected cases separately. Converted scans can have incorrect scale, open surfaces, hidden internal geometry or missing manufacturing features.
3. Build a [joint catalog](CATALOG17.md) to verify the sources and arrays, check split isolation, deduplicate fingerprints and evaluate point-to-view instance matching. Keep similar variants together. A match between representations of the same mesh does not establish language understanding.
4. Render the audited local catalog in a self-contained HTML file. Use the same checkpoint as the catalog. Reference searches default to Euclidean distance between normalized mesh bounds. Select neural similarity to compare learned embeddings. Text queries always use the neural model. Open the file locally, filter by creator or license and compare nearest shapes. The three panels show depth along X, Y and Z with independent contrast. Neural scores are cosine similarities. Keep this file private because it embeds metadata, depth previews and vectors.

```sh
python -m cadbench.gallery17 runs/catalog17 --output runs/gallery17.html
```

For [GrabCAD intake](GRABCAD17.md), preserve creator evidence and group STEP, STL and native exports of the same design. The [website terms](https://grabcad.com/terms) limit reuse and publication of site-related benchmarks. Keep these evaluations internal and check the intended use separately.

For individual Printables downloads, review the [platform terms](https://www.prusa3d.com/page/general-terms-and-conditions-of-use-of-the-prusa-websites_231226/) separately from each design license. Use authorized distribution channels for scale. Other sources include [Poly Haven](https://polyhaven.com/our-api) and [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/). Check each asset, retain provider and creator credit, and distinguish generated captions from independent human descriptions. No third-party files or private evaluations are bundled here.

### Check the geometric baseline

Run `python -m cadbench.spans17 runs/catalog17` on the same trusted local catalog. It estimates three relative dimensions independently from point extrema and foreground mask widths and heights, then ranks by Euclidean distance. Each axis appears in two views. Normalizing the summed pixel spans removes the common factor of two and global scale. Shared orientation and distinctive proportions can make this simple baseline very strong. Compare it with both retrieval directions before attributing instance matches to learned semantics. It cannot answer language queries.
