"""Build only the 3D cylindrical spine in the project's isolated OCCT runtime."""

import sys

if __name__ == "__main__":
    import cadquery as cq

    pitch, height, radius = map(float, sys.argv[1:4])
    cq.Wire.makeHelix(pitch, height, radius).exportBrep(sys.argv[4])
