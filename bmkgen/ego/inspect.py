"""Data check for one ego episode: what was read, what is missing, the hold segments and the scene facts.

  python -m bmkgen.ego.inspect <episode dir> --out <dir>
    -> <out>/ego_summary.json   (streams, coverage, segments, scene facts)
    -> <out>/ego_check.html     (same, with top view / height / hold timeline plots)
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np

from . import events, reader, scene


def coverage(ep: reader.EgoEpisode) -> dict:
    f = lambda a: round(float(np.isfinite(a).mean()), 4)   # noqa: E731
    out = {"head_pose": f(ep.T_world_head[:, 0, 3]), "left_wrist": f(ep.wrist["left"][:, 0, 3]),
           "right_wrist": f(ep.wrist["right"][:, 0, 3]), "body": f(ep.body[:, 0, 0])}
    for oid, o in ep.objects.items():
        out[f"obj:{oid}"] = f(o.T_world[:, 0, 3])
    return out


def summarize(ep: reader.EgoEpisode) -> dict:
    handles = {}
    for oid, o in ep.objects.items():
        h = scene.handle_point(scene.mesh_vertices(o.mesh)) if o.mesh else None
        handles[oid] = h["point"] if h else None
    segs = events.segments(ep, handles)
    facts = scene.analyse(ep, segs)
    return {"episode": ep.episode_id, "root": ep.root, "frames": ep.n, "fps": round(ep.fps, 3),
            "duration_s": round((ep.t_ns[-1] - ep.t_ns[0]) * 1e-9, 3), "missing": ep.missing,
            "coverage": coverage(ep), "map_points": int(len(ep.map_points)),
            "device": ep.calibration.get("deviceMetadata", {}),
            "segments": [s.to_dict() for s in segs], "scene": facts}


# ---------------------------------------------------------------- plots

def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def plots(ep: reader.EgoEpisode, S: dict) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    t = (ep.t_ns - ep.t_ns[0]) * 1e-9
    out = {}
    # top view
    fig, ax = plt.subplots(figsize=(7, 7))
    head = ep.T_world_head[:, :3, 3]
    lo = np.nanmin(head[:, :2], axis=0) - 1.5
    hi = np.nanmax(head[:, :2], axis=0) + 1.5
    P = ep.map_points
    if len(P):
        m = np.all((P[:, :2] > lo) & (P[:, :2] < hi), axis=1)
        ax.scatter(P[m, 0], P[m, 1], s=1, c="0.75", label="SLAM map")
    ax.plot(head[:, 0], head[:, 1], "k-", lw=1, label="head")
    for k, (oid, o) in enumerate(ep.objects.items()):
        p = o.T_world[:, :3, 3]
        c = cols[k % len(cols)]
        ax.plot(p[:, 0], p[:, 1], "-", c=c, lw=1.5, label=oid)
        d = S["scene"]["objects"][oid]
        if "start" in d:
            ax.plot(*d["start"]["pos"][:2], "o", c=c, ms=8)
        if "end" in d:
            ax.plot(*d["end"]["pos"][:2], "s", c=c, ms=8)
    fx = S["scene"].get("end_fixture")
    if fx:
        H = np.array([h["point"] for h in fx["hooks"]])
        ax.plot(H[:, 0], H[:, 1], "kx", ms=10, mew=2, label="hook (handle at end)")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8, loc="best")
    ax.set_title("top view (o start, s end)")
    out["top"] = _png(fig)
    # heights over time
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for k, (oid, o) in enumerate(ep.objects.items()):
        ax.plot(t, o.T_world[:, 2, 3], c=cols[k % len(cols)], label=oid)
    for side, ls in (("left", ":"), ("right", "--")):
        ax.plot(t, ep.wrist[side][:, 2, 3], "k" + ls, lw=0.8, label=f"{side} wrist")
    fl = S["scene"]["floor"].get("z")
    if fl is not None:
        ax.axhline(fl, c="brown", lw=1, label="floor")
    sp = S["scene"].get("start_support")
    if sp:
        ax.axhline(sp["top_z"], c="green", lw=1, label="start support top")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("z (m)")
    ax.legend(fontsize=7, ncol=4)
    out["height"] = _png(fig)
    # hold timeline + wrist distance
    fig, ax = plt.subplots(figsize=(10, 3))
    for k, (oid, o) in enumerate(ep.objects.items()):
        c = cols[k % len(cols)]
        p = o.T_world[:, :3, 3]
        for side, ls in (("left", ":"), ("right", "-")):
            ax.plot(t, np.linalg.norm(p - ep.wrist[side][:, :3, 3], axis=1), ls, c=c, lw=0.8)
        held = o.held_by > 0
        ax.fill_between(t, 0, 0.05, where=held, color=c, alpha=0.5, step="mid")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("object-wrist (m)")
    ax.set_title("bands = held_by > 0; solid = right wrist, dotted = left wrist")
    out["hold"] = _png(fig)
    return out


def write_html(S: dict, imgs: dict, path: Path) -> None:
    e = html.escape
    segs = "".join(
        f"<tr><td>{e(s['obj'])}</td><td>{s['grasp']}–{s['release']}</td><td>{s['held_by_code']}</td>"
        f"<td>{e(s['hand'])}</td><td>{e(str(s['handle_hand']))}</td><td>{s['finger_dist_m']}</td>"
        f"<td>{s['handle_finger_dist_m']}</td><td>{s['travel_m']}</td>"
        f"<td>{'ok' if s['ok'] else 'check'}</td><td>{e(s['note'])}</td></tr>" for s in S["segments"])
    doc = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>Ego 数据检查 {e(S['episode'])}</title>
<style>body{{font-family:-apple-system,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ccc;padding:3px 8px}}img{{max-width:100%}}
pre{{background:#f6f6f6;padding:8px;overflow-x:auto;font-size:12px}}</style></head><body>
<h1>Ego 数据检查：{e(S['episode'])}</h1>
<p>{S['frames']} 帧，{S['fps']} Hz，{S['duration_s']} s；SLAM 地图点 {S['map_points']}；缺失 / 未传完：{e(', '.join(S['missing']) or '无')}</p>
<h2>各数据流覆盖率</h2><pre>{e(json.dumps(S['coverage'], ensure_ascii=False, indent=1))}</pre>
<h2>抓取段</h2><table><tr><th>物体</th><th>帧</th><th>held_by</th><th>手</th><th>握把的手</th><th>手指-杯身 (m)</th><th>手指-杯把 (m)</th><th>位移 (m)</th><th></th><th>备注</th></tr>{segs}</table>
<h2>场景</h2><pre>{e(json.dumps({k: v for k, v in S['scene'].items() if k != 'objects'}, ensure_ascii=False, indent=1))}</pre>
<h3>物体起止</h3><pre>{e(json.dumps(S['scene']['objects'], ensure_ascii=False, indent=1))}</pre>
<h2>俯视图</h2><img src="data:image/png;base64,{imgs['top']}">
<h2>高度</h2><img src="data:image/png;base64,{imgs['height']}">
<h2>抓取与腕距</h2><img src="data:image/png;base64,{imgs['hold']}">
</body></html>"""
    path.write_text(doc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bmkgen.ego.inspect")
    ap.add_argument("episode")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep = reader.load(a.episode)
    S = summarize(ep)
    (out / "ego_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
    write_html(S, plots(ep, S), out / "ego_check.html")
    print(json.dumps({"missing": S["missing"], "coverage": S["coverage"],
                      "segments": [(s["obj"], s["grasp"], s["release"], s["hand"], s["handle_hand"],
                                    s["held_by_code"], s["travel_m"])
                                   for s in S["segments"]],
                      "floor": S["scene"]["floor"], "support": S["scene"]["start_support"],
                      "fixture": S["scene"]["end_fixture"], "walk": S["scene"]["walk"]}, ensure_ascii=False, indent=1))
    print("->", out / "ego_check.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
