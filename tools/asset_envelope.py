"""What size of asset a surface and a robot actually admit, measured once, before a BMK is built around one.

Why: on 12-11/12 dt_cloth_in spent a day at 0 layouts because its container was too tall for the table it stood on.
Every check the pipeline has runs per draw or per layout -- kin.reachable prefilters a point, reach_check.verify
plans a layout, feas_prior learns a task's draws, plan_precheck collides a path -- so an asset that simply does not
fit fails one draw at a time, 1500 times, and the rejection counts never name it. The cheap analytic reach model is
no help and actively misleads: it reported 0.70 m of forward reach at the release height and called the pose fine,
while the planner could not bring the arm down over the rim. Measured on the meeting table, a 0.20 m basket lost 12
of every 25 draws to verify_expand and a 0.088 m one 1 of 10.

So this sweeps one dimension of the asset through the REAL pipeline -- bmkgen run --until s5_layout, the same
sampler, the same remote genie plan check -- and reports where it stops working. The answer belongs to the (surface,
robot) pair rather than to one BMK: record it once and every later BMK on that table starts inside it, instead of
rediscovering the bound a day at a time.

Capping the draws per probe does not work, and is worse than not working (measured 12-12). The idea was that a
probe only has to answer "does this height lay out at all", so 15 draws should do where the project asks for
thousands. It saved 7% of 1161 s -- inside the noise, because the cost is not the draw count: per-draw time on a
shared devbox swung 11 to 36 s between runs of the SAME height. And at 15 draws a height that DOES lay out (0.06 m,
which needs ~22) came back as 0 layouts: a false "this asset does not fit", which is the one answer this tool must
never give. Parallelise the heights if this needs to be faster; do not cut the draws.


    python tools/asset_envelope.py projects/<p>.yaml --task <id> --asset <id> --src <asset.usdz>
        [--short 0.22] [--heights 0.06,0.09,0.12,0.16,0.20] [--out <dir>]
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COUNTS = re.compile(r"\[s5\] (\S+): (\d+)/(\d+) layouts in (\d+) tries; rejected (\{.*\})")


def run(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


def zscale(usd: Path, factor: float):
    """stretch the asset in z only, by editing the mesh points, so a sweep can hold the footprint while the rim moves.

    Uniform scale cannot do this: it takes the opening down with the height (and up, except k is clamped at 1), so a
    sweep built on it reports the same footprint at every step and silently measures nothing (12-12, first run).
    Editing points keeps this an ordinary asset with no composition arcs -- the same reason flattening works where a
    wrapper layer with xformOp:scale does not."""
    from pxr import Gf, Usd, UsdGeom
    st = Usd.Stage.Open(str(usd))
    for pr in st.Traverse():
        pb = UsdGeom.PointBased(pr)
        if pb:
            at = pb.GetPointsAttr()
            v = at.Get()
            if v:
                at.Set([Gf.Vec3f(q[0], q[1], q[2] * factor) for q in v])
        for op in UsdGeom.Xformable(pr).GetOrderedXformOps() if UsdGeom.Xformable(pr) else []:
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                t = op.Get()
                if t is not None:
                    op.Set(type(t)(t[0], t[1], t[2] * factor))
    st.Save()


def one(args, h, work: Path):
    """build the asset at height h, point a throwaway project at it, and run s5 for real"""
    usd = Path(args.mirror) / f"h{int(round(h * 1000)):03d}" / f"{args.asset}.usda"
    r = run([sys.executable, str(REPO / "tools" / "mk_basket_scale.py"), args.src, str(usd), str(args.short),
             f"Envelope probe of {args.asset} at {h:.3f} m.", str(h)])
    if r.returncode:
        return {"height_m": round(h, 3), "error": (r.stderr or r.stdout)[-200:]}
    size = re.search(r"([\d.]+) x ([\d.]+) x ([\d.]+) m", r.stdout)
    if size:                       # mk_basket_scale only shrinks uniformly: take the rim the rest of the way in z
        zscale(usd, h / float(size.group(3)))
        size = re.match(r"(.*)", "%s x %s x %.3f m" % (size.group(1), size.group(2), h))
        size = re.search(r"([\d.]+) x ([\d.]+) x ([\d.]+) m", size.group(1))

    # the devboxes read the assets from the CPFS mirror, not from this machine
    host, _, rroot = args.remote_mirror.partition(":")
    run(["ssh", host, "mkdir", "-p", f"{rroot}/{usd.parent.name}"])     # rsync only creates the last component
    rs = run(["rsync", "-a", str(usd.parent) + "/", f"{args.remote_mirror}/{usd.parent.name}/"])
    if rs.returncode:    # an unchecked sync is how this sweep first reported 'no height lays out' while every run
        return {"height_m": round(h, 3), "error": "mirror sync failed: " + (rs.stderr or "")[-200:]}

    y = work / f"probe_h{int(round(h * 1000)):03d}.yaml"
    s = Path(args.project).read_text()
    s = re.sub(r'(\{id: %s, path: ")[^"]*(")' % re.escape(args.asset), r"\g<1>%s\g<2>" % usd, s)
    s = re.sub(r"^name: .*$", f"name: {args.name}", s, flags=re.M)
    s = re.sub(r'^out: "[^"]*"$', f'out: "{args.out_tpl}"', s, flags=re.M)
    y.write_text(s)

    t0 = time.time()
    p = run([sys.executable, "-m", "bmkgen", "run", str(y), "--until", "s5_layout",
             "--force", "s0_ingest", "--llm", "off", "--yes"], cwd=REPO)
    m = None
    for line in (p.stdout or "").splitlines():
        g = COUNTS.search(line)
        if g and g.group(1) == args.task:
            m = g
    row = {"height_m": round(h, 3), "wall_s": round(time.time() - t0),
           "size_m": [float(x) for x in size.groups()] if size else None}
    if m:
        row.update(layouts=int(m.group(2)), want=int(m.group(3)), tries=int(m.group(4)), rejected=m.group(5))
    else:
        row["error"] = (p.stdout or p.stderr)[-200:]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--task", required=True)
    ap.add_argument("--asset", required=True, help="the bound asset to sweep")
    ap.add_argument("--src", required=True, help="its source .usdz, rescaled for each height")
    ap.add_argument("--short", type=float, default=0.22, help="short side to hold while the height varies")
    ap.add_argument("--heights", default="0.06,0.09,0.12,0.16,0.20")
    ap.add_argument("--work", default="/tmp/asset_envelope")
    ap.add_argument("--mirror", default="/home/yelin/codes/genie_sim_assets/objects/bmkgen_envelope")
    ap.add_argument("--remote-mirror",
                    default="mm-dev8:/mnt/training/robot_learning/users/yelin/sim/genie_sim_assets/objects/bmkgen_envelope")
    ap.add_argument("--name", default="envelope_probe")
    ap.add_argument("--out-tpl", default="{assets_root}/bmkgen_out/envelope_probe")
    a = ap.parse_args()

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = [one(a, float(h), work) for h in a.heights.split(",")]

    print("\n| height m | footprint | layouts | tries | wall s |")
    print("|---|---|---|---|---|")
    for r in rows:
        f = "x".join(f"{v:.3f}" for v in (r.get("size_m") or [])[:2]) or "-"
        print(f"| {r['height_m']:.3f} | {f} | {r.get('layouts', '-')}/{r.get('want', '-')} | "
              f"{r.get('tries', '-')} | {r.get('wall_s', '-')} |")
    good = [r["height_m"] for r in rows if r.get("layouts")]
    print(f"\ntallest that lays out: {max(good):.3f} m" if good else "\nno height in this sweep lays out")
    (work / "envelope.json").write_text(json.dumps(rows, indent=1))
    print(f"[envelope] {work / 'envelope.json'}")


if __name__ == "__main__":
    main()
