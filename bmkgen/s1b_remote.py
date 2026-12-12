"""Run s1b's Isaac physics tests on another machine over ssh (project `physics.host`, e.g. gpu4, the 4-GPU devbox): the workstation's
geniesim4 container is often fully loaded; the 4-GPU devbox has 4 mostly idle GPUs and runs the geniesim4 image in
host mode (tools/devbox_isaac.sh: $SIM/bin/geniesim-host-env.sh, /geniesim_assets -> its CPFS assets mirror).

    physics:
      host: gpu4                  # local (default) | an ssh host of the site file (bmkgen/sitecfg.py hosts)
      remote: {gpu4: {...}}           # optional overrides of that entry (python, root, path_map, host_env)

The s1b job files carry container paths (/geniesim_assets/...). The assets and the robot come from the host's mirror at
the same paths; the asset containers live in the out dir (artifacts/s1_annotate/<id>/asset.usda -> ../../s0_ingest/<id>/asset.usda
-> the asset files, all relative paths), so they are shipped into a sibling out dir of the same depth on the mirror,
bmkgen_out/<out name>__s1b_<stamp>_<pid>/ (removed afterwards), and the job paths are rewritten to it. Before the
tests the host compares a content digest of every asset dir and the robot USD with the workstation's: a stale mirror
aborts (s1b then runs locally). Each chunk is one Kit process on GPU 0 (Kit's default device, as in the verified
devbox runs): pinning Kit to another GPU (SimulationApp active_gpu / physics_gpu) crashed it at start or broke the
test scenes (2026-11-28). A chunk whose result misses an asset, or in which no test passed, counts as failed;
any failed chunk -> s1b runs all tests locally. Results come back as the chunk result JSONs with the paths
mapped back, so s1b reads them exactly as after a local run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List

from . import sitecfg
from .s5_remote import REMOTE_DEFAULTS, _cleanup, _code_entries, _fetch, _remap, _ssh, _tar_job, _tree_sha

ASSETS_HOST = sitecfg.path("assets_root").rstrip("/")   # this machine's assets root (= /geniesim_assets in the container), site paths.assets_root
ASSETS_CTR = "/geniesim_assets"
TIMEOUT_S = 2 * 3600
STAGGER_S = 10           # seconds between the Kit starts (three simultaneous starts aborted now and then)
PROC_TIMEOUT_S = 1200     # one Kit process (7 Kosmo assets in 3 processes: 77-86 s each on the 4-GPU devbox)
HOST_ENV = {n: h["host_env"] for n, h in sitecfg.get("hosts", {}).items() if h.get("host_env")}   # site hosts.<name>.host_env


def remote_cfg(ctx, host: str) -> dict:
    c = dict(REMOTE_DEFAULTS.get(sitecfg.canon_host(host), {}))      # old host names through site host_aliases
    c.setdefault("host_env", HOST_ENV.get(sitecfg.canon_host(host)))
    c.update((((ctx.p.raw.get("physics") or {}).get("remote") or {}).get(host)) or {})
    if not c.get("python") or not c.get("host_env") or not c.get("path_map"):
        raise RuntimeError(f"physics.host {host!r}: no remote config (python, host_env, path_map)")
    return c


def _mirror_root(rc: dict) -> str:
    for a, b in rc["path_map"]:
        if a.rstrip("/") == ASSETS_HOST:
            return b.rstrip("/")
    raise RuntimeError(f"no path_map entry for {ASSETS_HOST}")


def digest(asset_dirs: Dict[str, str], robot_usd: str) -> dict:
    """content digest of what the tests read from outside the out dir (paths as this machine sees them)"""
    return {"assets": {k: _tree_sha(Path(p)) for k, p in sorted(asset_dirs.items())}, "robot": _tree_sha(Path(robot_usd))}


def _sync_assets(host: str, rc: dict, asset_dirs: Dict[str, str], log=print) -> None:
    """rsync the asset dirs the tests read to the devbox mirror, so a new asset is shipped instead of refused.

    The remote side compares digests and gives up when they differ ("sync the mirror"). That message cost an hour on
    12-11 (npuuir) and the first two ST-2 runs on 12-12, each time for a megabyte of USD that nobody had copied yet.
    An unchanged dir costs rsync a stat per file."""
    seen = set()
    for src in sorted(set(asset_dirs.values())):
        d = os.path.dirname(src.rstrip("/")) if os.path.isfile(src) else src.rstrip("/")
        if d in seen or not os.path.exists(d):
            continue
        seen.add(d)
        dst = _remap(d, rc["path_map"])
        if dst == d:                      # not under a mirrored root: nothing to sync
            continue
        t0 = time.time()
        subprocess.run(["ssh", host, "mkdir", "-p", dst], capture_output=True, text=True)   # rsync will not make the parents
        r = subprocess.run(["rsync", "-a", "--timeout=180", d + "/", f"{host}:{dst}/"],
                           capture_output=True, text=True)
        if r.returncode:
            log(f"[s1b] mirror sync {os.path.basename(d)} -> {host} failed ({r.stderr.strip()[:200]}); "
                f"the remote digest check will decide")
        elif time.time() - t0 > 2:
            log(f"[s1b] mirror sync {os.path.basename(d)} -> {host} ({time.time() - t0:.0f} s)")


def run(ctx, jobs: List[dict], cfg: dict, log=print) -> List[dict]:
    """jobs: the per-chunk job dicts s1b would hand to physics_tests locally (container paths). Returns their result
    dicts (paths mapped back to the local out dir); raises on any failure (the caller then runs locally)."""
    host = cfg["host"]
    rc = remote_cfg(ctx, host)
    host = rc.get("ssh") or host                       # the ssh target of that site host
    out = Path(ctx.out).resolve()
    if not str(out).startswith(ASSETS_HOST + "/"):
        raise RuntimeError(f"out dir {out} is not below {ASSETS_HOST} (the job paths could not be mapped)")
    t0 = time.time()
    rel = out.relative_to(ASSETS_HOST)                                   # bmkgen_out/<name>
    name = f"{rel.name}__s1b_{time.strftime('%Y%m%d_%H%M%S')}_{__import__('os').getpid()}"
    ctr_out, ctr_job = f"{ASSETS_CTR}/{rel}", f"{ASSETS_CTR}/{rel.parent}/{name}"
    mroot = _mirror_root(rc)
    rdir = f"{mroot}/{rel.parent}/{name}"                                # host path of the job out dir
    pairs = [[ctr_out, ctr_job]]
    ids = sorted({a["asset_id"] for j in jobs for a in j["assets"]})
    entries = _code_entries()
    for aid in ids:      # s1_annotate/<id>/asset.usda references ../../s0_ingest/<id>/asset.usda (relative)
        for sub in ("s0_ingest", "s1_annotate"):
            d = ctx.art / sub / aid
            for f in sorted(d.rglob("*")) if d.exists() else []:
                if f.is_file():
                    entries.append((f"artifacts/{sub}/{f.relative_to(d.parent)}", f.read_bytes()))
    for k, j in enumerate(jobs):
        entries.append((f"artifacts/s1b_physics/_job_{k}.json", _remap(json.dumps(j, indent=1), pairs).encode()))
    asset_dirs = {a["id"]: a["path"] for a in ctx.p.assets if a.get("id") in ids and a.get("path")}
    robot = _remap(jobs[0]["rig"]["usd"], [[ASSETS_CTR, ASSETS_HOST]]) if jobs and jobs[0].get("rig", {}).get("usd") else ""
    want = digest(asset_dirs, str(robot))
    _sync_assets(host, rc, asset_dirs, log)
    entries.append(("digest_in.json", json.dumps({"want": want, "asset_dirs": {k: _remap(v, rc["path_map"]) for k, v in asset_dirs.items()},
                                                  "robot": _remap(str(robot), rc["path_map"])}).encode()))
    need = int(cfg.get("gpu_free_mb", 14000))
    # the GPU: the site host's allowed GPUs (gpus minus forbidden_gpus), the one with most free memory (before 12-01
    # always GPU 0 - another session's batch GPU on mm-dev4b)
    try:
        sh = sitecfg.host(sitecfg.canon_host(cfg["host"]))
        bad = set(sitecfg.forbidden_gpus(sitecfg.canon_host(cfg["host"])))
        allowed = [str(g) for g in (sh.get("gpus") or [0]) if str(g) not in bad] or ["0"]
    except Exception:  # noqa: BLE001 - not a site host (project physics.remote only): GPU 0 as before
        allowed = ["0"]
    q = shlex.quote
    script = f"""set -e
cd {q(rdir)}/code
{rc['python']} -m bmkgen.s1b_remote --digest {q(rdir)}/digest_in.json
[ -e /isaac-sim/python_packages ] || {{ echo "[s1b_remote] /isaac-sim missing (geniesim-host-links.sh)"; exit 3; }}
G=""; F=0
for g in {" ".join(allowed)}; do
  f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [ "$f" -gt "$F" ] && {{ G=$g; F=$f; }}
done
[ -n "$G" ] && [ "$F" -ge {need} ] || {{ echo "[s1b_remote] no GPU of [{" ".join(allowed)}] has {need} MB free (best: GPU $G $F MB)"; exit 4; }}
export BMKGEN_GPU=$G
echo "[s1b_remote] GPU $G ($F MB free, allowed {" ".join(allowed)}), {len(jobs)} Kit processes"
CODE=$(mktemp -d /tmp/bmkgen_s1b_XXXXXX)      # local copy, like tools/devbox_isaac.sh (Kit started from CPFS aborted now and then)
cp -r {q(rdir)}/code/bmkgen $CODE/
[ -d {q(rdir)}/code/robots ] && cp -r {q(rdir)}/code/robots $CODE/     # robot plugins (bmkgen/robot_api.py)
one() {{   # one Kit process; a run without a result file is tried again, 3 tries ("terminate called" or a traceback at
           # SimulationApp start on the loaded devbox, 2026-11-28: 1-3 of 3 starts failed at load 120-250)
  for t in 1 2 3; do
    timeout -k 10 {int(cfg.get("proc_timeout_s", PROC_TIMEOUT_S))} {q(rc['host_env'])} bash -c "cd $CODE && python3 -m bmkgen.physics_tests {q(ctr_job)}/artifacts/s1b_physics/_job_$1.json" \
      > {q(rdir)}/artifacts/s1b_physics/_isaac_$1.log 2>&1
    [ -s {q(rdir)}/artifacts/s1b_physics/_results_$1.json ] && return 0      # Kit may exit 0 after a failed start
    echo "[s1b_remote] Kit $1 gave no result (try $t)"; sleep 5
  done
  return 1
}}
pids=""
for k in $(seq 0 {len(jobs) - 1}); do
  one $k &
  pids="$pids $!"
  sleep {int(cfg.get("stagger_s", STAGGER_S))}
done
rc=0; for p in $pids; do wait $p || rc=$?; done
rm -rf $CODE
echo "[s1b_remote] Kit exit $rc"
"""
    blob = _tar_job(entries)
    try:
        for i in range(2):      # the ssh link drops now and then while the devbox is loaded (BrokenPipe, 2026-11-28)
            try:
                _ssh(host, f"mkdir -p {q(rdir)} && tar -C {q(rdir)} -xzf -", blob, timeout=900)
                break
            except (BrokenPipeError, ConnectionError, RuntimeError) as e:
                if i:
                    raise
                log(f"[s1b] remote {host}: shipping failed ({type(e).__name__}: {str(e)[:200]}); once more")
                time.sleep(5)
        log(f"[s1b] remote {host}: shipped {len(blob) / 1e6:.1f} MB to {rdir} ({time.time() - t0:.0f} s)")
        _ssh(host, script, timeout=TIMEOUT_S, log=log)
        res = []
        for k in range(len(jobs)):
            try:
                txt = _fetch(host, f"{rdir}/artifacts/s1b_physics/_results_{k}.json").decode()
            except RuntimeError:
                txt = None
            try:
                lg = _fetch(host, f"{rdir}/artifacts/s1b_physics/_isaac_{k}.log").decode(errors="replace")
                (ctx.art / "s1b_physics" / f"_isaac_remote_{k}.log").write_text(lg)
            except RuntimeError:
                pass
            r = json.loads(_remap(txt, [[ctr_job, ctr_out], [rdir, str(out)]])) if txt else None
            want_ids = {a["asset_id"] for a in jobs[k]["assets"]}
            if r is not None and not want_ids <= set(r.get("assets") or {}):     # the process died midway
                log(f"[s1b] remote chunk {k}: results for {sorted(set(r.get('assets') or {}))} of {sorted(want_ids)}")
                r = None
            if r is not None and not _plausible(r):
                log(f"[s1b] remote chunk {k}: every test failed (broken scene / Kit on {host}); not used")
                r = None
            res.append(r)
    finally:
        _cleanup(host, rdir)
    log(f"[s1b] remote {host}: {sum(r is not None for r in res)}/{len(jobs)} results in {time.time() - t0:.0f} s")
    return res


def _plausible(r: dict) -> bool:
    """False when no test of any asset passed: the Kit process ran but its scenes were broken (2026-11-28, Kit pinned to
    another devbox GPU: objects fell through the table, 19.7 m penetration)"""
    tests = [t for a in (r.get("assets") or {}).values() for t in ((a or {}).get("tests") or {}).values()]
    return not tests or any((t or {}).get("pass") for t in tests)


def _check_digest(path: str):
    d = json.loads(Path(path).read_text())
    got = digest(d["asset_dirs"], d["robot"])
    if got != d["want"]:
        bad = {k: (d["want"]["assets"].get(k), got["assets"].get(k)) for k in got["assets"]
               if got["assets"].get(k) != d["want"]["assets"].get(k)}
        if got["robot"] != d["want"]["robot"]:
            bad["robot"] = (d["want"]["robot"], got["robot"])
        raise SystemExit(f"[s1b_remote] inputs differ from the workstation (sync the mirror): {json.dumps(bad)[:800]}")
    print("[s1b_remote] mirror digest ok", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--digest", required=True, help="digest_in.json written by s1b_remote.run")
    _check_digest(ap.parse_args(argv).digest)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
