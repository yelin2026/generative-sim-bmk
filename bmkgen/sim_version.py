"""Which genie_sim / G2 control version bmkgen simulates with: the "sim version".

    id = sha256(genie digest, assets digest)[:12]
    genie digest  = content of the files of genie_sim the oracle / judge / planner path runs (spec() below):
                    geniesim_benchmark/**.py (minus the task registries eval_tasks/, llm_task/, tests/ and
                    benchmark/config/robot_init_states.py), geniesim_cli/src/**.py, the project's robot_cfg json and
                    every file of the URDF's robot_cfg dir (G2_crsB_90D: URDF + config.yaml)
    assets digest = every file of the robot USD's dir in genie_sim_assets (robot/G2_crsB_90d)
The id is content only: a genie_sim commit that touches nothing of the above keeps the id (stage caches stay valid);
the commit, whether those paths are dirty and a hash of the dirty files are recorded next to it.
Names starting with bmkgen_ (the task files s6 writes into genie_sim) are never part of the version.
robot_init_states.py is a task registry (each task's init state; s6 splices its own marked block, other windows add
theirs, uncommitted): its committed content is exported, it is not part of the digest.

Uses (see docs/USAGE.md 1.3):
  - pipeline._hash_inputs / reuse_key: stages with SIM_VERSION = True (s5..s9) hash the id, so a control update reruns
    exactly those stages; the stages record it in their summaries (sim_version.json, s5 summary, s7 / s8 / s9 files)
  - tools/sim_batch.py: export() at batch start (git archive of the committed tree + the robot dir, refuses dirty
    version paths unless --allow-dirty-genie), tools/sim_host_run.sh --genie-sync puts it into $SIM/genie_sim_versions/<id>
    on each sim host and verify() checks the digest there before anything runs
  - bmkgen.accept: a changed id against the previous acceptance triggers the regression probe (bmkgen/sim_regress.py)
Standalone (python 3.10, stdlib only: runs with the sim host's system python on a version dir):
    python3 sim_version.py verify <version dir> --expect <id> [--live-assets <assets root>]
    python3 sim_version.py describe <project.yaml|json>         (workstation: id, commit, dirty files)
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

SPEC_V = 1
PKG_REL = "source/geniesim_benchmark/src/geniesim_benchmark"
# what a version dir holds (the editable-installed genie packages + the VERSION their symlinks point to)
EXPORT_TREES = ["VERSION", "source/geniesim", "source/geniesim_benchmark", "source/geniesim_cli", "source/geniesim_ros"]
REGISTRY = [PKG_REL + "/benchmark/config/robot_init_states.py"]
META = "BMKGEN_SIM_VERSION.json"          # in the version dir root (= /workspace of the batch's sims)
ASSETS_SUB = ".bmkgen_assets"              # <version dir>/.bmkgen_assets/<robot dir rel> (8-GPU host: bind-mounted over the shared one)
TOOLS_SUB = ".bmkgen_tools"                # <version dir>/.bmkgen_tools/sim_version.py (verify on the host)
CACHE = Path(os.environ.get("BMKGEN_GENIE_EXPORTS") or Path.home() / ".cache" / "bmkgen" / "genie_versions")
_SKIP_DIRS = {"__pycache__", ".git"}


class DirtyGenie(RuntimeError):
    pass


def _skip_name(name: str) -> bool:
    return name.startswith(("bmkgen_", "._")) or name.endswith(".pyc")


def spec(raw: dict) -> dict:
    """the file set of the version, from the project (robot cfg / URDF / USD paths)"""
    robot = raw.get("robot") or {}
    if robot.get("hand") and not robot.get("robot_cfg"):    # end-effector preset (bmkgen/dexhand.py) not expanded yet
        try:
            from bmkgen import dexhand
            robot = dexhand.apply_to_robot(robot)
        except Exception:      # standalone on a sim host (verify() needs no spec) / hand plugin not installed here
            pass
    groups = [
        {"root": PKG_REL, "pat": ["*.py"], "skip": ["benchmark/config/eval_tasks", "benchmark/config/llm_task", "tests"]},
        {"root": "source/geniesim_cli/src", "pat": ["*.py"]},
        {"root": PKG_REL + "/app/robot_cfg", "pat": [robot.get("robot_cfg") or "G2_crsB_90d_wbc.json"], "flat": True},
    ]
    gs = str((raw.get("external") or {}).get("genie_sim") or "").rstrip("/")
    urdf = str(robot.get("urdf") or "")
    if gs and urdf.startswith(gs + "/"):
        groups.append({"root": os.path.dirname(urdf[len(gs) + 1:]), "pat": ["*"]})
    assets, robot_rel = [], None
    usd = str(robot.get("usd") or "")
    for h, c in raw.get("path_map") or []:
        h = h.rstrip("/")
        if c.rstrip("/") == "/geniesim_assets" and usd.startswith(h + "/"):
            robot_rel = os.path.dirname(usd[len(h) + 1:])
            assets = [{"root": robot_rel, "pat": ["*"]}]
    return {"v": SPEC_V, "genie": groups, "assets": assets, "robot": robot_rel, "registry": list(REGISTRY),
            "export": list(EXPORT_TREES)}


def roots(raw: dict, local: Callable[[str], str] = lambda p: p) -> tuple:
    """(genie_sim root, genie_sim_assets root) as this process sees them (host paths, or the container's)"""
    g = local(str((raw.get("external") or {}).get("genie_sim") or ""))
    a = ""
    for h, c in raw.get("path_map") or []:
        if c.rstrip("/") == "/geniesim_assets":
            a = local(h.rstrip("/"))
    return g, a


def in_group(rel: str, g: dict, registry=()) -> bool:
    root = g["root"].rstrip("/")
    if rel in registry or not rel.startswith(root + "/"):
        return False
    sub = rel[len(root) + 1:]
    parts = sub.split("/")
    if g.get("flat") and len(parts) > 1:
        return False
    if any(p in _SKIP_DIRS or _skip_name(p) for p in parts):
        return False
    if any(sub == s or sub.startswith(s.rstrip("/") + "/") for s in g.get("skip") or []):
        return False
    return any(fnmatch.fnmatch(parts[-1], p) for p in g["pat"])


def files(root: str, groups: List[dict], registry=()) -> Dict[str, str]:
    """{rel path: absolute path} of the group files under root"""
    out = {}
    if not root:
        return out
    for g in groups:
        base = os.path.join(root, g["root"])
        if not os.path.isdir(base):
            continue
        for d, dirs, fs in os.walk(base):
            dirs[:] = sorted(x for x in dirs if x not in _SKIP_DIRS and not _skip_name(x) and not g.get("flat"))
            for f in fs:
                p = os.path.join(d, f)
                rel = os.path.relpath(p, root).replace(os.sep, "/")
                if in_group(rel, g, registry) and os.path.isfile(p):
                    out[rel] = p
    return out


def _sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def digest(fs: Dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(fs):
        h.update(rel.encode() + b"\0" + _sha_file(fs[rel]).encode() + b"\n")
    return h.hexdigest()


def make_id(genie_digest: str, assets_digest: str) -> str:
    return hashlib.sha256(f"v{SPEC_V}\0{genie_digest}\0{assets_digest}".encode()).hexdigest()[:12]


def compute(genie_root: str, assets_root: str, sp: dict) -> dict:
    gf = files(genie_root, sp["genie"], sp.get("registry") or ())
    af = files(assets_root, sp["assets"]) if sp.get("assets") else {}
    gd, ad = digest(gf), digest(af)
    return {"id": make_id(gd, ad), "genie": {"root": genie_root, "digest": gd, "files": len(gf)},
            "assets": {"root": assets_root, "robot": sp.get("robot"), "digest": ad, "files": len(af)}}


# ----------------------------------------------------------------------------- git (workstation checkout)
def _git(root: str, *args, text=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", root, *args], capture_output=True, text=text)


def git_state(root: str, sp: dict) -> dict:
    """commit, and the version paths whose working-tree content differs from it (modified / untracked / deleted)"""
    r = _git(root, "rev-parse", "HEAD")
    if r.returncode != 0:
        return {"commit": None, "git_error": (r.stderr or "").strip()[:200]}
    st = {"commit": r.stdout.strip()}
    paths = sorted({g["root"] for g in sp["genie"]})
    s = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--", *paths, text=False)
    recs = s.stdout.decode(errors="replace").split("\0")
    dirty, i = [], 0
    while i < len(recs):
        rec = recs[i]
        i += 1
        if len(rec) < 4:
            continue
        xy, rel = rec[:2], rec[3:]
        if "R" in xy or "C" in xy:              # rename / copy: the next record is the source path
            src = recs[i] if i < len(recs) else ""
            i += 1
            if any(in_group(src, g, sp.get("registry") or ()) for g in sp["genie"]):
                dirty.append({"path": src, "status": "renamed away"})
        if any(in_group(rel, g, sp.get("registry") or ()) for g in sp["genie"]):
            dirty.append({"path": rel, "status": xy.strip() or "?"})
    h = hashlib.sha256()
    for d in sorted(dirty, key=lambda x: x["path"]):
        p = os.path.join(root, d["path"])
        h.update(d["path"].encode() + b"\0" + (_sha_file(p).encode() if os.path.isfile(p) else b"deleted") + b"\n")
    st.update(dirty=bool(dirty), dirty_files=dirty, dirty_hash=h.hexdigest()[:16] if dirty else None)
    return st


_CACHE: Dict[str, dict] = {}


def describe(raw: dict, local: Callable[[str], str] = lambda p: p, fresh: bool = False) -> dict:
    """the sim version as this process sees it: an exported version dir carries its META (commit, dirty), a git
    checkout is asked; content digests are always computed. Never raises (id "unavailable" + error)."""
    g, a = roots(raw, local)
    sp = spec(raw)
    key = json.dumps([g, a, sp], sort_keys=True)
    if not fresh and key in _CACHE:
        return _CACHE[key]
    try:
        info = compute(g, a, sp)
        meta = Path(g) / META
        if meta.is_file():
            m = json.loads(meta.read_text())
            info["genie"].update({k: m["genie"].get(k) for k in ("commit", "dirty", "dirty_files", "dirty_hash")},
                                 exported=True, export_id=m.get("id"))
        elif (Path(g) / ".git").exists():
            info["genie"].update(git_state(g, sp))
        if not info["genie"]["files"]:
            info["error"] = f"no genie files under {g}"
    except Exception as e:  # noqa: BLE001 - a stage hash must not crash on a missing tree
        info = {"id": "unavailable", "error": f"{type(e).__name__}: {e}"[:300]}
    _CACHE[key] = info
    return info


def short(info: dict) -> dict:
    """what summaries record"""
    g = info.get("genie") or {}
    return {"id": info.get("id"), "commit": (g.get("commit") or "")[:12] or None, "dirty": g.get("dirty"),
            "dirty_hash": g.get("dirty_hash"), "genie_digest": (g.get("digest") or "")[:16] or None,
            "assets_digest": ((info.get("assets") or {}).get("digest") or "")[:16] or None,
            **({"error": info["error"]} if info.get("error") else {})}


def stage_id(ctx) -> str:
    """the id a stage hashes (pipeline); ctx.local maps the project's host paths for container / host-mode runs"""
    return describe(ctx.p.raw, ctx.local).get("id") or "unavailable"


# ----------------------------------------------------------------------------- export (workstation)
def export(raw: dict, allow_dirty: bool = False, base: Optional[Path] = None, log=print) -> dict:
    """<base>/<id>/: the committed genie trees (git archive HEAD), with the dirty version files overlaid when
    allow_dirty, the robot dir under .bmkgen_assets/, this file under .bmkgen_tools/, META; its digest is checked
    against the working tree's. Returns META (+ "dir"). Raises DirtyGenie when version paths are dirty and not allowed."""
    base = Path(base or CACHE)
    g, a = roots(raw)
    sp = spec(raw)
    info = describe(raw, fresh=True)
    if info.get("error"):
        raise RuntimeError(f"sim version: {info['error']}")
    gs = info["genie"]
    if not gs.get("commit"):
        raise RuntimeError(f"genie_sim {g} is not a git checkout ({gs.get('git_error')}): cannot export a version")
    if gs.get("dirty") and not allow_dirty:
        lst = ", ".join(f"{d['status']} {d['path']}" for d in gs["dirty_files"][:12])
        raise DirtyGenie(f"genie_sim {g} has uncommitted changes in the version paths ({len(gs['dirty_files'])}): {lst}"
                         f"{' ...' if len(gs['dirty_files']) > 12 else ''}; commit them, or pass --allow-dirty-genie to "
                         f"ship them (recorded as dirty, hash {gs.get('dirty_hash')})")
    d = base / info["id"]
    if (d / META).is_file() and (d / ".complete").exists():
        m = json.loads((d / META).read_text())
        m["dir"] = str(d)
        log(f"[sim_version] export {info['id']} exists: {d}")
        return m
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / f".tmp_{info['id']}_{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    t0 = time.time()
    trees = [t for t in sp["export"] if _git(g, "cat-file", "-e", f"{gs['commit']}:{t}").returncode == 0]
    arc = subprocess.Popen(["git", "-C", g, "archive", "--format=tar", gs["commit"], *trees], stdout=subprocess.PIPE)
    tx = subprocess.run(["tar", "-x", "-C", str(tmp)], stdin=arc.stdout)
    arc.stdout.close()
    if arc.wait() != 0 or tx.returncode != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"git archive {gs['commit'][:12]} | tar failed ({arc.returncode}, {tx.returncode})")
    if gs.get("dirty"):                  # allowed: the working-tree content of the dirty version files
        for x in gs["dirty_files"]:
            src, dst = Path(g) / x["path"], tmp / x["path"]
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            elif dst.exists() or dst.is_symlink():
                dst.unlink()
    for rel, p in files(a, sp["assets"]).items():
        q = tmp / ASSETS_SUB / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
    (tmp / TOOLS_SUB).mkdir()
    shutil.copy2(Path(__file__), tmp / TOOLS_SUB / "sim_version.py")
    chk = compute(str(tmp), str(tmp / ASSETS_SUB), sp)
    if chk["id"] != info["id"]:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"export {chk['id']} != working tree {info['id']} (genie {chk['genie']['digest'][:12]} vs "
                           f"{gs['digest'][:12]}, assets {chk['assets']['digest'][:12]} vs {info['assets']['digest'][:12]}): "
                           "the tree changed during the export?")
    meta = {"id": info["id"], "spec": sp, "created": time.strftime("%F %T"), "source": {"genie_sim": g, "assets": a},
            "genie": {k: gs.get(k) for k in ("commit", "digest", "files", "dirty", "dirty_files", "dirty_hash")},
            "assets": {k: info["assets"].get(k) for k in ("robot", "digest", "files")}, "allow_dirty": bool(allow_dirty),
            "trees": trees}
    (tmp / META).write_text(json.dumps(meta, indent=1))
    (tmp / ".complete").write_text(time.strftime("%F %T"))
    if d.exists():
        shutil.rmtree(d)
    os.replace(tmp, d)
    log(f"[sim_version] exported {info['id']} (genie {gs['commit'][:12]}{', dirty ' + str(gs.get('dirty_hash')) if gs.get('dirty') else ''}, "
        f"{gs['files']} genie + {info['assets']['files']} robot files) -> {d} ({time.time() - t0:.0f} s)")
    meta["dir"] = str(d)
    return meta


# ----------------------------------------------------------------------------- verify (sim host)
VERIFIED = ".bmkgen_verified.json"


def _ok_stamp(vdir: str):
    """(mtime, size) of the marker a finished sync leaves, which dates the version dir's contents"""
    st = os.stat(os.path.join(vdir, ".bmkgen_ok"))
    return [int(st.st_mtime), st.st_size]


def verify(vdir: str, expect: Optional[str] = None, live_assets: Optional[str] = None, cache: bool = False) -> dict:
    """digest of a version dir (genie trees + its robot copy) against its META / expect; live_assets: also the robot
    dir under this assets root (4-GPU devbox: the shared copy the sims really load, no bind mount there)

    cache: trust a recorded digest of this dir when .bmkgen_ok has not moved since. A version dir is named after its
    own content digest, staged elsewhere and moved into place only once verified, so re-reading its 308 files on CPFS
    costs 548 s per batch (12-11 dt_towel: 14.1 min of the 27.5 went on startup, 548 s of it on this one check) and
    can only ever confirm what the path already says. live_assets is a different matter -- the shared robot dir can
    change under the version -- so it is re-read every time."""
    m = json.loads((Path(vdir) / META).read_text())
    sp = m["spec"]
    c = None
    cf = Path(vdir) / VERIFIED
    if cache and cf.is_file():
        try:
            q = json.loads(cf.read_text())
            if q.get("stamp") == _ok_stamp(vdir):
                c = q["compute"]
        except Exception:
            c = None
    if c is None:
        c = compute(vdir, os.path.join(vdir, ASSETS_SUB), sp)
        if cache:
            try:
                tmp = cf.with_suffix(".tmp")
                tmp.write_text(json.dumps({"stamp": _ok_stamp(vdir), "compute": c}))
                tmp.replace(cf)
            except OSError:
                pass
    r = {"dir": vdir, "id": c["id"], "expect": expect or m["id"], "genie_digest": c["genie"]["digest"][:16],
         "assets_digest": c["assets"]["digest"][:16], "genie_files": c["genie"]["files"], "assets_files": c["assets"]["files"]}
    r["ok"] = c["id"] == r["expect"] == m["id"]
    if live_assets:
        la = digest(files(live_assets, sp["assets"])) if sp.get("assets") else digest({})
        r["live_assets"] = {"root": live_assets, "digest": la[:16], "ok": la == c["assets"]["digest"]}
    return r


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="sim_version")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("vdir")
    v.add_argument("--expect")
    v.add_argument("--live-assets")
    v.add_argument("--cache", action="store_true", help="reuse a recorded digest while .bmkgen_ok has not moved")
    v.add_argument("--require-live", action="store_true", help="exit 4 when --live-assets differs from the version")
    d = sub.add_parser("describe")
    d.add_argument("project")
    g = sub.add_parser("digest", help="genie digest of a tree with a project's spec (s5 remote verify)")
    g.add_argument("--spec", required=True, help="json file with spec()")
    g.add_argument("--genie", required=True)
    g.add_argument("--assets", default="")
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        r = verify(a.vdir, a.expect, a.live_assets, cache=a.cache)
        print(json.dumps(r))
        if not r["ok"]:
            return 3
        if a.require_live and r.get("live_assets") and not r["live_assets"]["ok"]:
            return 4
        return 0
    if a.cmd == "digest":
        print(json.dumps(compute(a.genie, a.assets, json.loads(Path(a.spec).read_text()))))
        return 0
    txt = Path(a.project).read_text()
    if a.project.endswith((".yaml", ".yml")):
        import yaml
        raw = yaml.safe_load(txt)
    else:
        raw = json.loads(txt)
    print(json.dumps(describe(raw, fresh=True), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
