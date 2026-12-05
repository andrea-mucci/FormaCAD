# Reviewing and extracting multipart 3MF geometry

Use this offline reader for separately labelled positive components. A listing license can disagree with embedded notices. Inspect the package, upstream sources and platform permissions before making a rights decision.

```sh
umask 077
python -m cadbench.assembly17 audit runs/local/part.3mf
python -m cadbench.assembly17 build runs/local/source.jsonl --output runs/local/placed
python -m unittest tests.test_assembly17
```

The audit returns a package digest, coarse license and attribution signals, and counts of declared part subtypes. It never grants permission. It scans known metadata keys in model XML and the supported role configuration. Unknown metadata, other package members, inherited rights, ownership and platform terms still need human review. Use [the structural inventory](INVENTORY16.md) to investigate unsupported packages.

## Source and outputs

Supply one [reviewed organic inventory row](ORGANIC16.md) pointing to the original 3MF with its exact SHA-256. Set the target units to mm, record how you checked model units and supply both acquisition and local training decisions. The source must be independently cleared, with no unresolved parent material. Use an empty parent list for original work. Leave out the caption because one assembly description may mislabel individual components. This reader supports reviewed CC0-1.0 and CC-BY-4.0 labels. An unrecognized or conflicting embedded license or a detected copyright or attribution notice blocks automatic extraction for separate review. Absence of a notice provides no evidence of ownership.

A successful build creates one OBJ per placed leaf instance, an organic inventory in inventory.jsonl, and a dataset directory with validated arrays and index.jsonl. Each row retains creator credit, permissions, project, family and split alongside the source package digest, zero-based build index, part and object chain, source units and composed matrix. Repeated instances are separate placements of related geometry. Keep them together and deduplicate before estimating diversity. Rebuild a combined inventory with the organic pipeline to check split leakage across packages.

## Supported subset

The reader follows one package start relationship and declared package-local production component references. It requires a single model unit across parts, defaulting to millimetres per the core convention. For row vectors, it multiplies the child placement by each ancestor placement and finally the build transform, then converts to mm. Reflections reverse face winding. Model coordinates and build placements define geometry. Slicer source offsets and plate rearrangements are ignored.

A minimal model_settings.config under Metadata maps each build object ID to every leaf object ID in its component tree. For example, a build object numbered 9 with one positive component numbered 8 uses

```xml
<config>
  <object id="9">
    <part id="8" subtype="normal_part"/>
  </object>
</config>
```

For multipart files this explicit role format is required. Known project, filament and slice settings sidecars are ignored. For plain core files with only the content types, start relationship and one direct model mesh, the core model role is sufficient. Supported display colors are checked then discarded. Missing or ambiguous assignments, negative volumes, modifiers, unsupported configuration, mixed units, unknown required extensions, nonprintable instances and unbuilt resources block the whole package. Keep original files unchanged. Removing metadata or negative volumes would invalidate the review. The output preserves separate surfaces in build space. It cannot reconstruct Boolean cuts, a fused assembly, parametric history, print settings or physical fit.

The reader inherits archive and XML limits from the inventory, caps model/config XML at 32 MiB and 400,000 elements, and limits expansion to 4,096 visits, 256 instances, 300,000 faces and 400,000 vertices. Every leaf must also pass the [organic mesh checks](ORGANIC16.md). These checks cannot certify self-intersection freedom or printability. A private temporary directory holds intermediate files until all checks pass. Choose a fresh destination. No downloaded scripts, slicer instructions or external relationships are run.


## Reviewing independent components

The build command is all-or-nothing. For a separately reviewed source with independent components, the Python function `review_components(raw, license_name)` returns two lists after the full package passes structural and role checks. The first contains pairs of placement metadata and OBJ bytes. The second records failed geometry and reasons. A failed leaf may leave an incomplete design. Never present the surviving parts as a complete assembly. Keep a rejection ledger, carry the original rights and placement metadata into each organic inventory row, and rerun organic validation before use. This low-level function expects a caller that has already checked acquisition, source digest, permission and intended use. It does not grant those permissions.
