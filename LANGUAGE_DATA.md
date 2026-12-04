# Varying CAD descriptions without changing the target

The [renderer](cadbench/language_data.py) takes a trusted original fitting or validation row and a seed. It keeps the original split, ID and design family. The calling pipeline assigns each variant a new ID and keeps its source in the same partition. Evaluation rows are ineligible. Validation variants remain reserved for evaluation or model selection.

Each variant can change feature order, measurement order, stock wording, placement phrases and units. A linked diameter is stated once and referred to by feature elsewhere. The referring phrase can precede the definition. Dimensions with equal numeric values remain independent when the original slots differ.

The renderer tracks each original dimension through a unique marker. Once the description is complete, it converts those markers to measurements and parses the finished text again. Entry `permutation[j]` identifies the old slot corresponding to new slot j. Every slot must appear exactly once as a measurement. References in the recipe and requested edit are renumbered. Reversing that permutation must reproduce the original recipe, measurements and edit.

These checks establish label consistency for trusted source recipes. They cannot detect every confusing phrase. The descriptions use a finite set of project-written templates and sometimes read like abbreviated engineering notes. They increase language variety without adding independent designs or outside authors. Evaluate free writing separately.

Run `.venv/bin/python -m unittest tests.test_language_data -v` to check all eligible sources at one seed, split rejection and a geometric regression covering shared diameters alongside an independently editable diameter of the same size.
