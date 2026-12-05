# Extending a private geometry batch

The Gen-23 intake adds reviewed Wikimedia Commons surfaces to an existing **training-only** Commons collection. It rebuilds that collection and labels the topology of each accepted training mesh. It leaves protected data in their original collections. These geometry labels are available for future supervision and diagnostics.

## Inputs

Follow the [Commons review guide](INTAKE22.md) to prepare a new candidate directory with a local inventory, original license evidence, attribution, change records and checked files. Only standalone CC0 1.0 and CC BY 4.0 records are eligible. Review the actual object, source history and other applicable rights. Do not include human prompts or evaluation examples.

Pass the prior training batch with both its release and train directories. Supply every other historical bounded index as protected, including newer evaluation reservations. Supply only the latest cumulative Commons training batch as the previous argument. Omit superseded copies of that same training batch from the protected list.

```sh
umask 077
python -m cadbench.intake23 --root runs/reviewed \
  --previous runs/batch22 \
  --protected runs/earlier/bounded runs/held-out/bounded \
  --output runs/batch23 --workers 2
python -m unittest tests.test_intake22 tests.test_intake23
```

The command checks consistency between the previous inventory, archived permissions, training manifest and bounded index. All previously protected index digests must remain present. You must still supply any newer protected collections. Every retained source is reprocessed and checked with the same rules as new sources. If an earlier source becomes ineligible, review the conflict before rebuilding. The command publishes a local directory only after every previous source survives and at least one new source qualifies.

Protected comparisons cover project, family, creator ID, normalized creator credit, source, asset identity, original and derived bytes, normalized geometry and the previous surface similarity heuristic. Siblings within training may share families and authors. A descriptor match alone can exclude unrelated designs, particularly simple or symmetric shapes. Conversely, aliases or altered copies may evade the screen. Keep the source evidence and inspect overlap before any new evaluation.

## Outputs

Use the resulting release and train directories together. Replace the earlier Commons training batch when combining collections. Count only the new IDs in the manifest toward dataset growth. The Gen-22 loader still reads the training arrays. Rebuilding may change observation order and sampled poses. Keep earlier checkpoints paired with their original inputs.

The private topology.json file links parent and current manifests by digest. Each entry gives a normalized mesh digest, the genus of the closed triangular surface, and counts of horizontal section loops at the midpoints of 16 equal height intervals in the supplied orientation. Genus follows from the Euler characteristic after checking connectedness, edge pairing, vertex fans and winding. Section intersections are joined by mesh edge identity. At a vertex elevation, the count uses the limit just above the plane.

A tunnel increases genus. A blind recess can change section loops while leaving genus unchanged. Two loops may also be disconnected islands. Sampling can miss small details. These labels describe the processed mesh, which may have been simplified. They cannot establish author intent, exact CAD history, absence of self-intersections, dimensions or printability. Keep geometry, manifests, labels, attribution, observations and fitted weights private.
