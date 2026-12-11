"""Why a cloth/container draw finds "no spot": the areas each placement actually has to sample from.

s5 only reports how often a draw was rejected, never how much room the rejected placement had, so a failing project
gives the same "sample: no spot" whether the zone is 1 cm2 short or empty from the start. This walks one task's draws
the way bmkgen/cap_tasks.py does and prints, per draw, the free area left for the cloth and for the container.

    .venv/bin/python tools/s5_zone_probe.py projects/<p>.yaml <task_id> [draws]
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bmkgen import cap_tasks, rules
from bmkgen.pipeline import Ctx, Project
from bmkgen.stages import s5_layout as S5

proj, task_id = sys.argv[1], sys.argv[2]
draws = int(sys.argv[3]) if len(sys.argv) > 3 else 8

ctx = Ctx(Project.load(proj), llm_enabled=False)
w = S5.World(ctx)
tasks, _ = S5.load_tasks(ctx)
t = next(x for x in tasks if x.task_id == task_id)

b = t.bindings
tid, cid = b["obj"], b["container"]
ta, ca = w.asset(tid), w.asset(cid)
print(f"cloth {tid} size {[round(float(x), 3) for x in ta.size]}")
print(f"container {cid} size {[round(float(x), 3) for x in ca.size]}")

for seed in range(draws):
    S = S5.Sampler(w, t, np.random.default_rng(seed))
    src = S.surf("src")
    removed = sum((w.scene_prims_of(x) for x in (tid, cid)), [])
    free = w.free_region(src, removed)
    from shapely.geometry import Point, Polygon
    edge = Polygon(src.polygon).exterior
    if seed == 0:
        xs = [p[0] for p in src.polygon]
        ys = [p[1] for p in src.polygon]
        print(f"surface {src.name}: {max(xs) - min(xs):.2f} x {max(ys) - min(ys):.2f} m, free {free.area:.2f} m2")
        print(f"container edge-max {cap_tasks._cont_edge_max(S, src, ca):.3f} m, "
              f"release z {cap_tasks._cont_release_z(S, src, ca):.3f} m, "
              f"reach {cap_tasks._cont_reach_fwd(cap_tasks._cont_release_z(S, src, ca)):.2f} m")
    try:
        st = cap_tasks._cloth_stance(S, src, removed, max_edge=cap_tasks._cont_edge_max(S, src, ca))
    except S5.SampleError as e:
        print(f"seed {seed}: stance: {e}")
        continue
    d_edge = edge.distance(Point(st[0], st[1]))

    def usable(a, zone, avoid=()):
        reg = free.buffer(-(0.5 * min(a.size[0], a.size[1]))).intersection(zone)
        for q in avoid:
            reg = reg.difference(q.buffer(0.5 * min(a.size[0], a.size[1]) + rules.OBJECT_GAP_M))
        return reg

    cloth_zone = cap_tasks._box_zone(st, (cap_tasks.CLOTH_FWD[0], float((w.cfg or {}).get("cloth_fwd_max", cap_tasks.CLOTH_FWD[1]))), cap_tasks.CLOTH_LAT)
    rc = usable(ta, cloth_zone)
    cfwd = min(float((w.cfg or {}).get("cont_fwd_max", cap_tasks.CONT_FWD[1])),
               cap_tasks._cont_reach_fwd(cap_tasks._cont_release_z(S, src, ca)))
    cont_zone = cap_tasks._box_zone(st, (cap_tasks.CONT_FWD[0], cfwd), cap_tasks.CONT_LAT)
    # the container is drawn AFTER the cloth and must clear its footprint: without that subtraction the probe
    # reports room that the sampler never has (12-11)
    try:
        tpl, tpoly = cap_tasks._place_rect(S, src, st, tid, removed, cloth_zone, st[2] + math.pi / 2, edge=0.03)
    except S5.SampleError:
        tpoly = None
    rk = usable(ca, cont_zone, avoid=[tpoly] if tpoly is not None else ())
    print(f"seed {seed}: stance {d_edge:.3f} m from the edge | cloth zone {cloth_zone.area * 1e4:6.0f} cm2 "
          f"-> usable {rc.area * 1e4:6.0f} | container zone {cont_zone.area * 1e4:6.0f} cm2 -> usable {rk.area * 1e4:6.0f} "
          f"(fwd {cap_tasks.CONT_FWD[0]:.2f}-{cfwd:.2f}, cloth {'placed' if tpoly is not None else 'NO SPOT'})")
