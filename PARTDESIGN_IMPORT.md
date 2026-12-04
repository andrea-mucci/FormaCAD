# PartDesign import and sketch constraints

The static importer reads the saved XML feature history and the Body’s stored boundary representation. It translates a supported linear feature chain into editable solid operations. The geometry check compares the reconstruction to the stored Body in the same coordinate frame. Incoming documents are never opened or recomputed in FreeCAD.

## Supported history

- One untransformed Body with a terminal tip. Each feature has a distinct preceding sketch and references its immediate predecessor. The first feature is a Pad.
- Dimension-length Pads and Pockets along Z, including reversed direction and symmetric depth. Sketches can be detached or mapped to the standard XY plane. The importer uses the saved XY-aligned placement and supports simple arithmetic VarSet expressions for placement, length and driving dimensions.
- One axis-aligned rectangular outline made from four edges, or one outer circle. Either may enclose disjoint circular holes. Construction lines, circles and points are recorded separately from the solid profile.
- Supported constraints include endpoint coincidence, horizontal and vertical alignment, axis distances, edge length, radius, diameter, equal line lengths or circle radii, point-on-axis and symmetry about a point or principal axis. Only the linear cases represented by the importer are accepted.

The importer rejects unsupported active driving constraints, external sketch geometry, ambiguous bodies, suppressed features, non-normal or tapered extrusions, rotations, face attachments and nonlinear history. Arcs, arbitrary polygons, revolutions and patterns remain outside this grammar.

## What an edit means

The sketch translator solves linear relationships among rectangle bounds, circle centres and radii. It checks the resulting coordinates against the saved values within 0.000001 mm. A rectangle retains its rectangular topology even if the source sketch was underconstrained. Free coordinates keep their saved values. The translator does not rerun FreeCAD’s general constraint solver on the incoming source.

A driving dimension without a VarSet expression becomes an editable parameter. For example, `Sketch_C8` refers to constraint 8 using zero-based source indexing and `Pad_Length` controls extrusion length. A shared VarSet property keeps its property name and can drive several dimensions. Read `design.json` for the exact mapping.

Under `metadata.partdesign`, the feature list records order, sketch links, lengths and direction. Sketch records contain geometry, construction flags, constraint attributes, handling status and solved coordinate expressions. Rectangle coordinates are ordered minimum X, maximum X, minimum Y, maximum Y. Circles follow in descending original radius order, each storing X, Y and radius. Frozen coordinate indices refer to that sequence. Reference and inactive constraints remain recorded without driving the reconstruction.

The original graph checks that edits keep inner loops strictly inside their outline and mutually disjoint. These guards cover each source sketch independently. They cannot establish clearances between different features. Direct edits to exported files can bypass source-specific guards. Revalidate every proposed edit against an independent target before relying on it. Reconstructed features and constraint identities can differ from the source.

## Regression check

Run `.venv/bin/python -m unittest tests.test_partdesign_import -v` from the project root. A locally authored fixture creates a reversed Pad from a symmetric rectangle with equal circular holes and construction geometry. The test independently changes the height and hole diameter in FreeCAD, compares that edited shape against the translated graph and checks rejection of invalid edits and malformed histories.
