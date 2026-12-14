#!/usr/bin/env python3
"""Cut one work surface and the floor out of a scanned scene, and write them as a scene of their own.

A 3DGS room carries the whole room into every episode: its walls and props are in every camera frame and in the
collision mesh, and for a task that happens entirely on one table none of that is the task (12-13). This writes a
scene with exactly two things in it -- a slab with the surface's own outline at its own height, on legs, and a floor
-- in the SAME world coordinates, so a layout's stance and object placements carry over unchanged.

  tools/bare_scene.py <scene_meta.json> <surface> <out_dir> [--margin M]
"""
import argparse
import json
import math
from pathlib import Path

# USD defaults a Mesh to catmullClark: a 206-gon tabletop extruded 3 cm then renders as a fan of stripes radiating
# from the polygon's first vertex, which is what the 12-13 dt_towel videos showed. Every mesh here is flat, so none.
# A video is read by eye, and the first bare-scene videos were unreadable: wall, table and floor all came out
# white (12-13). They were not overexposed one by one -- every albedo was between 0.55 and 0.72 under a dome of
# 1000, so they clipped to the same white together. These three are spread apart on purpose, and the dome is
# tinted rather than walled in, because geometry behind the robot would join the drive-clearance checks that the
# accepted layouts already passed.
TOP_RGB = "(0.62, 0.55, 0.44)"
PED_RGB = "(0.30, 0.28, 0.26)"
FLOOR_RGB = "(0.34, 0.37, 0.42)"
DOME_RGB = "(0.50, 0.53, 0.58)"
DOME_INTENSITY = 2000

SLAB_T = 0.03          # table top thickness
PEDESTAL = 0.40        # central pedestal side -- not corner legs: the bounding box of a scanned table reaches
                       # further than the table does, and a leg out there stands where the robot does (12-13)
FLOOR = 12.0           # floor plate side
FLOOR_T = 0.02


def _prism(name, poly, z0, z1, colour=TOP_RGB):
    """the outline itself, extruded: top and bottom n-gons plus a quad per edge (collision = its convex hull)"""
    n = len(poly)
    pts = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly]
    counts = [n, n] + [4] * n
    idx = list(range(n - 1, -1, -1)) + list(range(n, 2 * n))
    for i in range(n):
        j = (i + 1) % n
        idx += [i, j, n + j, n + i]
    return f"""
        def Mesh "{name}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            uniform token physics:approximation = "convexHull"
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [{", ".join(str(c) for c in counts)}]
            int[] faceVertexIndices = [{", ".join(str(i) for i in idx)}]
            point3f[] points = [{", ".join("(%.4f, %.4f, %.4f)" % q for q in pts)}]
            color3f[] primvars:displayColor = [{colour}]
        }}"""


def _box(name, cx, cy, z0, z1, sx, sy, mat="Table"):
    hx, hy, hz = sx / 2.0, sy / 2.0, (z1 - z0) / 2.0
    cz = (z0 + z1) / 2.0
    pts = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
           (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    idx = [i for f in faces for i in f]
    return f'''
        def Mesh "{name}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
        )
        {{
            uniform token physics:approximation = "convexHull"
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [{", ".join(["4"] * 6)}]
            int[] faceVertexIndices = [{", ".join(str(i) for i in idx)}]
            point3f[] points = [{", ".join("(%.4f, %.4f, %.4f)" % p for p in pts)}]
            color3f[] primvars:displayColor = [{PED_RGB if mat == "Table" else FLOOR_RGB}]
            double3 xformOp:translate = ({cx:.4f}, {cy:.4f}, {cz:.4f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta"); ap.add_argument("surface"); ap.add_argument("out")
    ap.add_argument("--margin", type=float, default=0.0, help="grow the outline by this fraction about its centre")
    a = ap.parse_args()
    m = json.loads(Path(a.meta).read_text())
    s = next((x for x in m["surfaces"] if x["name"] == a.surface), None)
    if s is None:
        raise SystemExit("no surface %s in %s (have %s)" % (a.surface, a.meta, [x["name"] for x in m["surfaces"]]))
    poly = [(float(p[0]), float(p[1])) for p in s["polygon"]]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    top = float(s["top_z"])
    floor_z = float(m.get("floor_z") or 0.0)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    sx, sy = x1 - x0, y1 - y0
    if a.margin:
        poly = [(cx + (x - cx) * (1.0 + a.margin), cy + (y - cy) * (1.0 + a.margin)) for x, y in poly]
    body = [_prism("Top", poly, top - SLAB_T, top),
            _box("Pedestal", cx, cy, floor_z, top - SLAB_T, PEDESTAL, PEDESTAL)]
    out = Path(a.out); (out / "genie_g2").mkdir(parents=True, exist_ok=True)
    (out / "scene.usda").write_text(f'''#usda 1.0
(
    defaultPrim = "World"
    doc = "{a.surface} of {m.get("scene_id", "?")} and the floor, nothing else (tools/bare_scene.py): same world coordinates as the scanned scene, so stances and placements carry over."
    kilogramsPerUnit = 1
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def PhysicsScene "PhysicsScene"
    {{
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
    }}

    def Scope "Light"
    {{
        def DomeLight "DomeLight"
        {{
            float inputs:intensity = {DOME_INTENSITY}
            color3f inputs:color = {DOME_RGB}
        }}
    }}

    def Xform "Aligned"
    {{
        def Xform "Furniture"
        {{{"".join(body)}
        }}

        def Xform "Ground"
        {{{_box("Floor", cx, cy, floor_z - FLOOR_T, floor_z, FLOOR, FLOOR, mat="Floor")}
        }}
    }}

    def Xform "Objects"
    {{
    }}
}}
''')
    (out / "genie_g2" / "background.usda").write_text(f'''#usda 1.0
(
    defaultPrim = "World"
    doc = "genie_sim (G2) scene for bmkgen: the bare {a.surface} scene, no room"
    kilogramsPerUnit = 1
    metersPerUnit = 1
    subLayers = [
        @../scene.usda@
    ]
    upAxis = "Z"
)

over "World"
{{
}}
''')
    print(json.dumps({"out": str(out), "surface": a.surface, "top_z": round(top, 4), "floor_z": round(floor_z, 4),
                      "slab_xy": [round(sx, 3), round(sy, 3)], "centre": [round(cx, 3), round(cy, 3)]}))


if __name__ == "__main__":
    main()
