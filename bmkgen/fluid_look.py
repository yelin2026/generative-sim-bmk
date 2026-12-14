"""Stills of a recorded pour, to judge how the liquid looks without rendering a whole video (12-14).

A replay video of a pour takes minutes to render and the liquid is a few hundred pixels of it; this renders a handful of
frames around the moment the recording says the liquid is airborne, from the head camera and from a close camera beside
the receiving container, once per look variant, and prints which material the particles are really bound to.

    tools/run_in_isaac.sh -m bmkgen.fluid_look <episode.json> --out <dir> [--look target] [--variants authored clear]

<episode.json>: {"hook": ..., "task": ...} as bmkgen/videos.py writes them into <out>/videos/_jobs/*.json (container
paths). Output: <out>/<variant>_<view>_t<sim time>.jpg, <out>/sheet_<view>.jpg (rows = variants) and <out>/fluid_look.json (material report, frame times).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from . import fluid
from . import render_replay as rr

# look variants: shader inputs of the particles' material and the drawn sphere radius as a factor of the true one
VARIANTS = {
    "beads": {"opacity": 1.0, "roughness": 0.27, "ior": 1.46, "r_scale": None, "mesh": None, "render": "rt"},  # old look
    "glass_rt": {"opacity": 1.0, "roughness": 0.27, "ior": 1.46, "r_scale": None, "mesh": "glass", "render": "rt",
                 "aniso": False},                                                                 # first try (plastic)
    "omni_rt": {"opacity": 1.0, "roughness": 0.27, "ior": 1.46, "r_scale": None, "mesh": "omni", "render": "rt"},
    "omni_pt": {"opacity": 1.0, "roughness": 0.27, "ior": 1.46, "r_scale": None, "mesh": "omni", "render": "pt"},
}


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """USD camera xform (row-vector 4x4) at eye looking at target: the camera looks down its -Z with +Y up"""
    import numpy as np
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3], M[3, :3] = x, y, z, eye
    return M


def material_report(stage, pi) -> list:
    from pxr import UsdShade
    out = []
    for t in pi.GetPrototypesRel().GetTargets():
        proto = stage.GetPrimAtPath(t)
        mat, rel = UsdShade.MaterialBindingAPI(proto).ComputeBoundMaterial()
        row = {"prototype": str(t), "type": proto.GetTypeName(), "material": str(mat.GetPath()) if mat else None,
               "binding_rel": str(rel.GetPath()) if rel else None, "shaders": []}
        if mat:
            for c in mat.GetPrim().GetChildren():
                sh = UsdShade.Shader(c)
                if not sh:
                    continue
                ins = {}
                for i in sh.GetInputs():
                    v = i.Get()
                    ins[i.GetBaseName()] = v if isinstance(v, (int, float, str, bool)) else str(v)
                row["shaders"].append({"path": str(c.GetPath()), "id": sh.GetIdAttr().Get(), "inputs": ins})
        out.append(row)
    return out


def set_look(stage, pi, base_r, v, surf=None) -> None:
    from pxr import Sdf, UsdGeom, UsdShade
    rr.liquid_render_settings(v.get("render", "rt"))
    if surf is not None:
        surf.aniso = v.get("aniso", True)
        surf.set_visible(bool(v.get("mesh")))
        if v.get("mesh"):
            surf.set_look(v["mesh"])
        img = UsdGeom.Imageable(pi)
        img.MakeInvisible() if v.get("mesh") else img.MakeVisible()
    for t in pi.GetPrototypesRel().GetTargets():
        proto = stage.GetPrimAtPath(t)
        if proto.IsA(UsdGeom.Sphere):
            r = base_r if v["r_scale"] is None else 0.001 * v["r_scale"]
            UsdGeom.Sphere(proto).GetRadiusAttr().Set(float(r))
        mat = UsdShade.MaterialBindingAPI(proto).ComputeBoundMaterial()[0]
        if not mat:
            continue
        for c in mat.GetPrim().GetChildren():
            sh = UsdShade.Shader(c)
            if not sh:
                continue
            for k in ("opacity", "roughness", "ior"):
                inp = sh.GetInput(k)
                (inp or sh.CreateInput(k, Sdf.ValueTypeNames.Float)).Set(float(v[k]))


def save_jpg(img, path: Path) -> None:
    from PIL import Image
    Image.fromarray(img).save(path, quality=90)


def contact_sheet(grid, path: Path, scale: float = 0.5) -> None:
    """rows of images (one row per variant) as one jpg, each tile scaled down, row label in the corner"""
    from PIL import Image, ImageDraw
    rows = [(name, [Image.fromarray(i) for i in imgs]) for name, imgs in grid if imgs]
    if not rows:
        return
    w, h = rows[0][1][0].size
    tw, th = int(w * scale), int(h * scale)
    sheet = Image.new("RGB", (tw * max(len(r) for _, r in rows), th * len(rows)), (0, 0, 0))
    dr = ImageDraw.Draw(sheet)
    for y, (name, imgs) in enumerate(rows):
        for x, im in enumerate(imgs):
            sheet.paste(im.resize((tw, th)), (x * tw, y * th))
        dr.rectangle([0, y * th, 8 * len(name) + 10, y * th + 18], fill=(0, 0, 0))
        dr.text((5, y * th + 3), name, fill=(255, 255, 0))
    sheet.save(path, quality=88)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t", type=float, help="sim time to centre on (default: the recording's most airborne moment)")
    ap.add_argument("--span", type=float, default=0.8, help="seconds either side of --t")
    ap.add_argument("--step", type=float, default=0.4)
    ap.add_argument("--dist", type=float, default=0.38, help="close camera distance from the container, m")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--size", type=int, nargs=2, default=[960, 720])
    a = ap.parse_args(argv)
    import numpy as np
    ep = json.loads(Path(a.episode).read_text())
    hook, out = Path(ep["hook"]), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((hook / "meta.json").read_text())
    result = json.loads((hook / "result.json").read_text()) if (hook / "result.json").exists() else {}
    head, times, pos = fluid.read_recording(hook)
    z = pos[:, :, 2]
    t_c = a.t if a.t is not None else float(times[int((z.max(1) - z.min(1)).argmax())])
    frames = rr.read_frames(hook, 0.05, rr.episode_end(result))
    want = [t_c + d for d in np.arange(-a.span, a.span + 1e-6, a.step)]
    picks = [min(frames, key=lambda f: abs(f["t"] - w)) for w in want]
    size = tuple(a.size)

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": size[0], "height": size[1]})
    report = {"episode": str(hook), "t_centre": round(t_c, 2), "times": [round(f["t"], 2) for f in picks]}
    try:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("omni.replicator.core")
        import carb
        carb.settings.get_settings().set_int("/rtx/post/aa/op", rr.VIDEO_AA)
        app.update()
        inputs = ep.get("inputs") or rr.task_inputs(ep.get("task") or meta["task"])
        rp = rr.Replay(inputs, meta, frames[0], size, hook=hook)
        if rp.fluid is None:
            raise SystemExit("no fluid recording applied")
        stage, pi = rp.stage, rp.fluid.pi
        report["fluid"] = rp.fluid.info
        report["material_after_setup"] = material_report(stage, pi)
        base_r = rp.fluid.info["radius_m"]
        # close view: the replay's own liquid camera (render_replay FluidReplay.side_camera), as in the videos
        if "liquid" not in rp.views:
            raise SystemExit("the replay made no liquid camera")
        rp.views["close"] = rp.views.pop("liquid")
        rp.ann["close"] = rp.ann.pop("liquid")
        report["close_cam"] = rp.fluid.info.get("camera")
        rp.apply(picks[0], 0.0)
        rp.render(rr.WARMUP_RENDERS)
        report["shots"] = []
        grid = {"close": [], "head": []}
        for vn in a.variants:
            v = VARIANTS[vn]
            set_look(stage, pi, base_r, v, rp.fluid.surf)
            rp.fluid.k = None                      # positions are put back on the next apply
            rp.render(rr.WARMUP_RENDERS)            # new material / render mode settles before the first still
            prev_t = picks[0]["t"]
            row = {"close": [], "head": []}
            for fr in picks:
                rp.apply(fr, fr["t"] - prev_t)
                prev_t = fr["t"]
                imgs = rp.render()
                for view in ("close", "head"):
                    if view in imgs:
                        p = out / f"{vn}_{view}_t{fr['t']:06.2f}.jpg"
                        save_jpg(imgs[view], p)
                        report["shots"].append(str(p.name))
                        row[view].append(imgs[view])
            for view in grid:
                grid[view].append((vn, row[view]))
            report.setdefault("material_by_variant", {})[vn] = material_report(stage, pi)
            if rp.fluid.surf is not None:
                report.setdefault("surface", {})[vn] = dict(rp.fluid.surf.stats)
        for view, rows in grid.items():
            contact_sheet(rows, out / f"sheet_{view}.jpg")
        print(json.dumps({k: report[k] for k in ("t_centre", "times", "fluid", "close_cam")}, indent=1), flush=True)
        print(json.dumps(report["material_after_setup"], indent=1, default=str), flush=True)
    except BaseException as e:
        import traceback
        report["error"] = traceback.format_exc()
        print("FLUID_LOOK_ERROR", report["error"], flush=True)
    finally:
        (out / "fluid_look.json").write_text(json.dumps(report, indent=1, default=str))
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
