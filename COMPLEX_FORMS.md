# Beyond plates: curved supports, assemblies and sculpted parts

Gen-16 implements [two tangent support profiles](CURVE16.md), [offline mesh preparation](ORGANIC16.md) and [3MF inspection](INVENTORY16.md). The broader research track below remains a proposal. Gen-15 reads sectioned plate requests. Existing [sweep and loft experiments](SPATIAL14.md) are a starting point for a wider shape vocabulary. No community model files are distributed here.

## What the model should produce

| Request | Representation | Acceptance test |
|---|---|---|
| A curved support with fixed mounting points | Constrained sketch, spline spine, section profiles, sweep, ribs, attachment frames | Move a mounting point or change the section thickness. Check the interfaces, tangent continuity, solid validity and clearance again. |
| An enclosure with a sculpted roof | Exact shell, opening and mating surfaces in OCCT, plus a separately bounded relief or mesh | Resize the insert. The seat and closure must still fit, with details kept outside the clearance region. |
| A decorative figure with repeated organic scales | Part hierarchy, repeatable motifs where possible, local mesh or implicit surface for irregular detail | Compare silhouettes from unseen views, surface distances, connected components and printable wall thickness. Inspect fine detail at target scale. |

A mesh can show shape without recording the original sketches, construction order or parameter dependencies. Mark recovered features as hypotheses. Keep the original data, predicted editable controls, confidence and validation evidence separate. Ask which dimensions must follow one another when several designs explain the same surface.

## Collection and permissions

1. Start with creator contributions, authorized exports or an explicitly permitted source interface. Account access alone cannot establish collection or training rights. Check current platform terms, rate limits and permission for the intended scope before any automation. Keep credentials outside the repository.
2. Record each asset separately, including text, photos, renders, source CAD, mesh variants and assembly instructions. Track source ID, canonical URL, revision, creator credit, retrieval date, license version, evidence of permission, remix parents and content digest. Keep private annotations, attribution details and removal requests in a restricted registry.
3. Review acquisition, local training, commercial use, publishing examples, sharing derivatives and releasing weights separately. Quarantine missing, incompatible or disputed permissions. Record any attribution and share-alike obligations. Never infer rights to photos or captions from a mesh license. Prefer explicit opt-in for the pilot.
4. Keep provenance through preprocessing and checkpoint creation. A removal request should identify every affected derivative and training run. Rebuild affected datasets and assess affected checkpoints before further release.

A future Printables collection should start with a small reviewed sample. An authorized archive with a rights manifest is sufficient for development. Sign-in details are unnecessary for that route.

## Dataset pipeline

- **Inventory** each project, assembly, component and variant. Preserve units, transforms and mating relationships. Treat slices and machine instructions as untrusted data. Isolate parsers, cap archive expansion, disable macros, external references and network access. Never execute downloaded scripts directly.
- **Extract** editable histories from native CAD where available. STEP can provide exact surfaces and topology. Inspect 3MF units, components and transforms. Require scale evidence for STL. Save untouched originals and record every repair. Reject corrupt geometry and route uncertain scale or part boundaries to review.
- **Describe** function, style, constraints, interfaces, movable parts and print orientation separately. Pair user wording with revision-specific assets. Label synthetic captions and inferred dimensions. Keep human corrections and before/after edits. Avoid using a project title as a complete specification.
- **Render** aligned orthographic and perspective views, masks, depth and normals. Save cameras and physical scale. Sample surface points with extra density near seams, holes and fine detail. Cache expensive products by source and preprocessing version.
- **Split** connected groups of remixes, revisions, components, near-duplicate geometry and renders together. Use a separate creator holdout. Audit normalized shape similarity across splits. Report coverage and rejection reasons by source and family.
- **Validate** self-intersections, manifoldness, normals, disconnected shells, minimum walls, mating gaps and intended openings. Slice under recorded printer, material and nozzle profiles. Compare unsupported regions, support volume and time. Record physical fit and print outcomes independently. A successful slice alone cannot establish strength or thermal suitability.

## Training and release sequence

1. Generate synthetic brackets with arcs, tangent splines, transitions and editable mounting frames. Reserve entire curve families and attachment layouts. Train feature and reference prediction with masked losses for missing history. Advance when edit tests preserve the interfaces and existing plate tests still pass.
2. Pilot roughly 100 rights-cleared projects spanning curved functional parts, mixed assemblies and sculptures. Measure usable yield, annotation time, duplicate rate, processing cost and storage before scaling. Include failures. Freeze a creator-disjoint evaluation set before tuning.
3. Train a small view and point encoder from scratch alongside the text encoder. Align descriptions, parts and renders, then predict part boundaries, exact interfaces and candidate operations. Compare text alone, text with views and text with geometry on the same splits. Require measurable gains before increasing model size.
4. Add a mesh or signed-distance decoder for freeform regions. Reserve analytic surfaces and exclusion volumes around interfaces. Keep editable dimensions in a dependency graph. Validate combinations after changing controls. Label exports as fully parametric, partially editable or mesh-only.
5. Measure geometry, edit success, clarification burden, visual fidelity and print outcomes separately. Publish only approved assets and reproducible synthetic fixtures. Scale collection after a rights review and a pilot cost estimate. Consider expert routing only if separate shape families demonstrably interfere in the shared model.

## Example pilot record

For a hypothetical lantern with a textured canopy, model the insert seat, removable base and alignment tabs as exact geometry. Store the canopy relief as a separate surface. A useful test enlarges the insert while preserving the tab clearance and visible motif scale. A second test changes the texture density while keeping every mating surface fixed. Evaluate the resulting assembly and parts separately.

Use one asset record per file. The following empty record belongs in the review queue. Fill in evidence before assigning any training split. Keep view and geometry derivatives linked to the same family.

```json
{
  "schema": "formacad.asset.proposed.v1",
  "project_id": null,
  "family_id": null,
  "component_id": null,
  "parent_asset_ids": [],
  "source": {"url": null, "revision": null, "retrieved_utc": null, "creator_credit": null},
  "asset": {"sha256": null, "media_type": null, "units": null, "transform_to_assembly": null},
  "rights": {
    "license": null,
    "evidence_id": null,
    "acquisition": "unknown",
    "local_training": "unknown",
    "commercial_use": "unknown",
    "redistribution": "unknown",
    "weight_release": "unknown"
  },
  "geometry": {"representation": null, "history_origin": null, "interfaces": [], "checks": []},
  "language": {"origin": null, "revision": null, "reviewed": false},
  "split": null,
  "status": "pending_review"
}
```

This is a proposed interchange format. There is no live site importer in Gen-15.
