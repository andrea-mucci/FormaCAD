# Editable synthetic shapes and a tunnel-count experiment

A curved channel can pass all the way through an object even when no camera can see through it. Conversely, two overlapping branches can look like a closed loop. This experiment asks how reliably three registered depth views distinguish blind wells from through channels.

## Generate and edit

Run these commands from the repository root in the project Python environment. Use a private working directory. The default build generates 2,048 training examples. Increasing the count extends an existing build. A single writer stages each shape in a temporary directory and checks existing array hashes before publishing the index. Preserve the index and environment with the dataset.

```sh
umask 077
python -m cadbench.organic28 --output runs/fluted --count 2048
cp runs/fluted/shape-000002/record.json runs/edited.json
# Change fields inside the recipe object before rebuilding.
python -m cadbench.organic28 --rebuild runs/edited.json --output runs/edited.stl
```

Each record stores an editable recipe, dimensions, measured area and volume, and a normalized mesh fingerprint. In its neighboring NPZ, `triangles_mm` is the complete reference. The remaining arrays contain 2,048 sampled points and normals, three masked depth images and registration information. Keep reference triangles out of model inputs.

The outer profile has radial flutes. Each horizontal section can rotate, change scale and move sideways with height. The recipe defines one to three channels. The first `through` channels traverse the entire height. Others terminate at `floor_fraction` of the height. Radius and height use millimetres, twist uses radians and bend is measured in multiples of the radius. The generator triangulates the end caps and connects corresponding perimeter samples across sections. It checks manifold connectivity, orientation, positive volume and the expected Euler characteristic. These checks cannot certify absence of self-intersections or minimum printable thickness. Inspect edited outputs. The STL is a sampled surface and the JSON retains the parameters.

## Train the independent classifier

```sh
python -m cadbench.tunnels28 train --root runs/fluted --output runs/probe28
python -m cadbench.tunnels28 evaluate --weights runs/probe28/model.pt --output runs/heldout28.json
python -m cadbench.tunnels28 evaluate --weights runs/probe28/model.pt --root "$EVALUATION" --output runs/external28.json
```

The classifier sees three masks and three centered depths normalized by image scale. Three convolutional blocks feed a global average and four logits. Training uses inverse class frequency weights, AdamW, 24 epochs and seed 2804. The network can predict zero through three tunnels. Larger references count as errors. It has no role in selecting CAD candidates.

Training uses three to eight flutes. The default synthetic evaluation draws 128 other seeds and uses nine or ten flutes. It rejects repeated normalized meshes. These are related shapes from one generator. External evaluation uses one mesh per reviewed project. Keep those results local. The two controls always predict the most common training label or take the largest number of enclosed background regions seen in any single silhouette. Check both before attributing a gain to learned geometry.

## Measured results

On the 128 held-out shapes, the 10,488-parameter classifier counted tunnels correctly on 63 (49.2%). The majority guess scored 46 (35.9%) and the silhouette rule scored 92 (71.9%). The classifier recovered only 3 of the 11 three-tunnel shapes. See the [synthetic results](results/gen28/tunnels.json) for the class breakdown.

Keep this classifier experimental. The silhouette rule is the stronger baseline on this family, and both methods can miss a curved passage hidden from all three views. A useful next test would add oblique views and score unseen shape families separately.
