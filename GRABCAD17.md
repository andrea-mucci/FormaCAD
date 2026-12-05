# Offline GrabCAD intake

Use this importer with individually reviewed files already on your machine. It has no downloader, credential handling or publication step. [GrabCAD’s guidance on model use and sharing](https://help.grabcad.com/article/246-how-can-models-be-used-and-shared) describes private use, attribution and conditions for public or commercial uses. Account access alone does not establish permission for model training or weight release. Verify the applicable platform terms, creator permissions, upstream rights and intended use. Leave unresolved decisions unknown and keep the material private.

## Prepare one row per file

```sh
umask 077
mkdir -p runs/local/grabcad
python -m cadbench.grabcad17 template > runs/local/grabcad/source.jsonl
# Complete the row privately, including digests from sha256sum.
python -m cadbench.grabcad17 build runs/local/grabcad/source.jsonl --output runs/local/reviewed
python -m unittest tests.test_grabcad17
```

Use a fresh destination. The template deliberately withholds the file. Follow the [organic inventory schema](ORGANIC16.md) and add an evidence object with path and sha256. Both the source file and evidence file must be ordinary files beneath the manifest directory. Use lowercase SHA-256 hex and relative paths. The evidence file may be a saved permission statement with scope, review date, provenance and any restrictions. Keep credentials and unnecessary personal data out of the record.

Supply a canonical HTTPS GrabCAD library model URL without query parameters, creator ID and credit, stable project and family IDs, revision, UTC retrieval timestamp, component ID, split and unit evidence. Use empty parent lists for independently cleared originals. This importer does not resolve remixes or accept captions. Inspect embedded notices before marking a row reviewed. Both acquisition and local_training must explicitly allow the intended use. Record commercial_use, redistribution and weight_release independently as allow, deny or unknown. The importer checks recorded decisions and evidence digests. It cannot authenticate a license or interpret evidence.

## File handling and limits

- STEP and STP enter a separate Linux process using isolated Python, CadQuery and OCCT. It accepts one valid positive-volume solid and generates a triangular OBJ in millimetres. Set units to mm and verify imported dimensions. Tessellation uses CadQuery tolerance 0.05 and angular tolerance 0.2 radians. Assemblies, unsupported references, invalid solids and failures are withheld. The worker has a temporary working directory, a minimal environment, a 60-second wall timeout, 45 CPU seconds, 3 GiB address space and a 32 MiB output file limit. These resource limits do not provide a security sandbox. Use an isolated offline environment for untrusted native files.
- STL enters unchanged. Record its actual unit and evidence because STL has no reliable unit declaration.
- FCStd remains inventory only even after review. The reader checks archive bounds, parses Document.xml and counts object types and the presence of license fields. It never launches FreeCAD, executes macros or creates training arrays from a native document.

A batch accepts at most 100 rows, 32 MiB per source and 1 MiB per evidence file. Invalid manifest structure stops the batch. Withheld rows and reasons appear in quarantine.json, including inventories listed in native.json. Disputed duplicate bytes, project or creator split overlaps, and geometry failures are excluded. Review cross-batch overlaps separately.

The top-level summary.json reports intake counts. The accepted inventory.jsonl and mesh files support joint processing with other reviewed sources. Preserve the original manifest, evidence and source files privately alongside the output. If any mesh reaches validation, candidates.jsonl records the attempted inventory underlying the organic dataset summary, including names of subsequently removed failures. The dataset/index.jsonl file lists passing point, normal, mask and depth arrays. An empty index means no accepted geometry. No output is automatically approved for publication or training runs.
