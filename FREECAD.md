# FreeCAD worker

The Linux launcher starts a separate Python process with a fresh profile and separate library paths. It uses a local FreeCAD 1.1 installation with native variable sets. This keeps the FreeCAD and CadQuery OCCT builds apart. It provides no security sandbox. Use trusted, generated fixture records only.

## Select a runtime

The tested Snap revisions were FreeCAD 2904, Core 24 revision 2307 and KF6 Core 24 revision 69. The default launcher loads the installed FreeCAD Snap libraries and the Core 24 Python 3.12 runtime directly. It also needs the matching KF6 Core 24 libraries. Override the three roots with `FREECAD_SNAP`, `FREECAD_CORE` and `FREECAD_KF` to select specific revisions. Record resolved revision paths with `readlink -f /snap/{freecad,core24,kf6-core24}/current` when reproducing a run.

For a distribution package or another compatible installation, set `FREECAD_PYTHON` to the absolute path of its matching Python interpreter. Set `FREECAD_LIB` to the directory containing FreeCAD.so if the interpreter does not find it automatically. Confirm imports before benchmarking.

```sh
scripts/freecad-python -c 'import FreeCAD, Part; print(FreeCAD.Version(), Part.OCC_VERSION)'
```

## Run an editable plate fixture

From the project root, use a fresh output directory each time. Duplicate artifact paths are rejected. Worker stdout can contain native library diagnostics. Read the JSON Lines file for per-record success or failure.

```sh
D=$(mktemp -d)
echo '{"id":"plate","kind":"plate","w":60,"d":40,"t":5,"m":5,"h":4}' > "$D/in.jsonl"
scripts/freecad-python cadbench/freecad_worker.py "$D/in.jsonl" "$D/out.jsonl" "$D/parts"
cat "$D/out.jsonl"
```

Each accepted fixture produces an editable FCStd and a STEP export. The worker uses native Part primitives, Boolean cuts and expressions referencing a Dimensions variable set. It reopens and recomputes the original document, compares volume, exports the original solid, then increases width by 5% in memory and checks the resulting solid and volume change. For plates it also measures all four cylindrical centres and diameters at the original and increased widths. The saved document remains unchanged. Per-record timings include those operations. Peak RSS is the process high-water mark in KiB on Linux. Failed records may leave partial files and must be excluded using the success flag.

Input dimensions are in millimetres. The plate has four holes of diameter h with edge margin m measured to their centres. The tray uses m for wall and floor thickness. The block uses w, d and t. The washer and tube share the same annular construction of outer diameter w, inner diameter h and height t.

## Verify that a native edit preserves mounting margins

Run after the plate example. Inspect the rebuilt cylindrical faces independently of the parameter expressions.

```sh
scripts/freecad-python - "$D/parts/plate.FCStd" <<'PY'
import math, sys
import FreeCAD as app
import Part
doc = app.openDocument(sys.argv[1])
for w in (60, 80, 90):
    doc.Dimensions.SpanX = w
    doc.recompute()
    shape = doc.getObject("Difference003").Shape
    holes = [f.Surface for f in shape.Faces if isinstance(f.Surface, Part.Cylinder)]
    assert len(holes) == 4 and all(math.isclose(h.Radius, 2) for h in holes)
    actual = {(round(h.Center.x, 6), round(h.Center.y, 6)) for h in holes}
    expected = {(x, y) for x in (5-w/2, w/2-5) for y in (-15, 15)}
    assert actual == expected and math.isclose(shape.Volume, w*40*5 - 80*math.pi)
    print(w, sorted(actual), shape.Volume)
app.closeDocument(doc.Name)
PY
```

These checks exercise synthetic designs. They do not establish extraction yield on independent FreeCAD projects or compatibility with arbitrary workbenches.
