# Hybrid CAD reference collection

Each example is a **target** for evaluating a design request. It includes an editable FreeCAD part, a CadQuery program, two STEP states, a recipe and a construction graph. No model prediction is presented as a target.

Start with `examples/p00000/part.FCStd`. In FreeCAD select Dimensions and edit a Param_pN property, then recompute. Slot @N in the recipe maps to pN. The edit_request field describes the change represented by edit-0.step. Start from the nominal file for each edit. Check the result after making any other change. Native interactive editing does not enforce every compiler constraint.

## Data files

* requests.jsonl contains the prompt, normalized text, ordered measurements in mm, operation tokens, split, source and edit for each ID. The numeric values follow mention order. The token sequence references those values and can reuse one slot in multiple operations.
* evidence.jsonl records individual CAD checks, native and STEP hashes, parameter changes and reference differences.
* audit.json summarizes the paired states and checks for duplicate geometry in the original coordinate frame.
* review.json records limited admission for this local training experiment. General training permission stays false. All inputs were authored for this project. No external design corpus was used.

## Geometry conventions

Stock is a rectangular plate or circular disk centered on the XY origin with its bottom at zero. Width follows X, depth follows Y and plate thickness or disk thickness follows Z. Disk diameter supplies both spans. Hole and post sizes are diameters. A square opening uses side length. Pockets are blind cylinders cut downward from the top. Bosses and posts rise above the top. Other openings go through. The X or Y pair lies at positive and negative quarter spans along that axis. The four-position pattern uses every combination of those quarter offsets. All feature axes are vertical. No thread, fit, material, tolerance or slicer instruction is implied.

## Splits

The seeded generator created 18 designs for each of 148 combinations of operations. It varied measurements, unit spelling, phrasing, measurement order and selected shared dimensions. There are 112 combinations available for fitting, 12 reserved for checkpoint selection and 24 reserved for testing. Within each fitting combination, 14 examples train the model, two test new dimensions and two test alternate wording. Each source and its edit stay together. The additional challenge contains 24 manually written requests with explicit reference recipes. These were written for the same grammar before measuring model performance. They are a small language stress test.

All construction combinations share a fixed layout and known primitive vocabulary. Different parameterizations can be structurally similar. The checks establish geometric agreement for the two measured states using software paths that share OCCT. They give no guarantee of printability, functional suitability or behavior across an unrestricted parameter range.
