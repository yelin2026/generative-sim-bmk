"""Videos of the BMK episodes: pick the s8 oracle runs to show, render them (bmkgen/render_replay.py) where their
recorded states are, and write <out>/videos/index.html.

    python -m bmkgen.cli videos P.yaml                       # per task 1 successful episode + every failed one
    python -m bmkgen.cli videos P.yaml --all                 # every s8 episode
    python -m bmkgen.cli videos P.yaml --tasks cola orange   # tasks whose id contains one of these
    python -m bmkgen.cli videos P.yaml --index-only          # only rebuild index.html from the videos on disk
    python -m bmkgen.cli videos P.yaml --pick pick.json --no-failures   # only these layouts ({task: [layout, ...]}:
                                                             # accept's default, the BMK's own layouts)
    options: --per-task N (successes per task, default 1), --no-failures, --speed 2 --fps 20 --size 960 720,
             --parallel 4 (8-GPU host jobs at once), --force (render again), --dry-run (list, render nothing)

Where an episode is rendered: its run dir has the full states.jsonl locally -> tools/run_in_isaac.sh (the local
container); the run dir has a SIM_LOCATION note (older runs: P110_LOCATION; the sim host kept states.jsonl / snapshots.jsonl there) -> tools/sim_host_run.sh
(the job json lives in <out>/videos/_jobs, synced with the out dir; the mp4 is written into the run dir and comes back
with the run dirs). Every video: <run dir>/bmkgen_video.mp4 + bmkgen_video.json (receipt: frames, gripper restore
error, wall time / error). An episode whose video exists is skipped unless --force.

`accept` runs this as its last step (videos), so every acceptance ends with videos of what it built.
"""
from __future__ import annotations

import argparse
import ast
import glob
import html
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
VIDEO = "bmkgen_video.mp4"

_GPU_ORDER: dict = {}     # (host, gpus) -> GPU order for the slots of this run (read once, see the slot pick below)


def _t(base: int) -> int:
    """ssh / scp budget, stretched by BMKGEN_LINK_SLOW when the workstation's WAN link is crawling (12-13)"""
    return int(base * float(os.environ.get('BMKGEN_LINK_SLOW') or 1))


def _runs(summary: dict) -> list:
    r = summary.get("runs") or []
    if isinstance(r, str):
        try:
            r = ast.literal_eval(r)
        except (ValueError, SyntaxError):
            return []
    return r if isinstance(r, list) else []


def host_path(ctx, path: str) -> str:
    """container path (what the run summaries record) -> this machine's path (ctx.local only maps inside Isaac)"""
    path = ctx.local(path)
    for host, ctr in ctx.p.path_map:
        if path == ctr or path.startswith(ctr.rstrip("/") + "/"):
            return host + path[len(ctr):]
    return path


def collect(ctx, tasks: List[str] = None, pick: Optional[dict] = None) -> List[dict]:
    """one row per (task, layout) with an s8 oracle run: hook dir, run dir, ok, where its states are"""
    rows = []
    try:                                # the tasks / layouts of the current build (s6 manifest); older s8 dirs are stale
        man = json.loads((ctx.out / "manifest_g2m.json").read_text())
        current = {(e["task_id"], e["layout"]) for e in man}
    except (OSError, ValueError, KeyError):
        current = None
    for d in sorted(glob.glob(str(ctx.art / "s8_oracle") + "/*/")):
        tid = Path(d).name
        if tasks and not any(t in tid for t in tasks):
            continue
        if current is not None and not any(t == tid for t, _ in current):
            continue
        for f in sorted(glob.glob(d + "L*_summary.json")):
            if current is not None and (tid, Path(f).name.split("_")[0]) not in current:
                continue
            if pick is not None and Path(f).name.split("_")[0] not in (pick.get(tid) or []):
                continue
            s = json.loads(Path(f).read_text())
            runs = [r for r in _runs(s) if isinstance(r, dict) and r.get("result_json")]
            if not runs:
                continue
            hook = Path(host_path(ctx, runs[-1]["result_json"])).parent
            run_dir = hook.parent.parent
            if (hook / "states.jsonl").exists():
                where = "local"
            elif (run_dir / "SIM_LOCATION").exists() or (run_dir / "P110_LOCATION").exists():   # P110_LOCATION: older runs
                where = "remote"
            else:
                where = None
            rows.append({"task_id": tid, "layout": s.get("layout") or Path(f).name.split("_")[0], "ok": bool(s.get("ok")),
                         "genie_task": s.get("task"), "hook": str(hook), "run_dir": str(run_dir), "where": where,
                         "video": str(run_dir / VIDEO), "duration_s": s.get("duration_s")})
    return rows


def select(rows: List[dict], per_task: int = 1, failures: bool = True, all_: bool = False) -> List[dict]:
    if all_:
        return list(rows)
    out, by = [], {}
    for r in rows:
        by.setdefault(r["task_id"], []).append(r)
    for tid, rs in by.items():
        ok = [r for r in rs if r["ok"]][:per_task]
        bad = [r for r in rs if not r["ok"]] if failures else []
        if not ok and not bad and rs:
            bad = rs[:1]
        out += ok + bad
    return out


def title(r: dict) -> str:
    return f"{r['task_id']}  {r['layout']}  (s8 oracle)"


def _chunks(xs, n):
    n = max(1, min(n, len(xs)))
    return [xs[i::n] for i in range(n)]


def _hostenv_cmd(ctx, jf: Path, stamp: str, log=print, slot: int = 0):
    """ssh command rendering job jf on the sim host when the site marks it kind hostenv; None otherwise"""
    from . import sitecfg
    name = os.environ.get("BMKGEN_SIMHOST") or (sitecfg.accept_host() or "").split(",")[0]
    h = sitecfg.host(name) if name and name != "local" else {}
    if h.get("kind") != "hostenv" or not h.get("ssh"):
        return None
    try:
        vid = json.loads((ctx.out / "sim_version.json").read_text())["id"]
    except (OSError, ValueError, KeyError):
        log("videos: no sim_version.json: cannot pick the genie_sim version dir on the devbox")
        return None
    # project + pid: two `videos` runs started in the same second shared bmkgen_videos_<stamp> and overwrote each
    # other's job files (12-09: JSONDecodeError in remote_1 of both SimReady projects)
    tag = re.sub(r"[^A-Za-z0-9_-]", "_", str(ctx.p.name))
    code = f"{h['tmp_root']}/bmkgen_videos_{stamp}_{tag}_{os.getpid()}"
    rj = f"{code}/{jf.name}"
    subprocess.run(["ssh", h["ssh"], f"mkdir -p {code}"], check=True, timeout=_t(120))
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "--exclude", ".git", str(REPO / "bmkgen"), str(REPO / "tools")]
                   + ([str(REPO / "robots")] if (REPO / "robots").is_dir() else []) + [f"{h['ssh']}:{code}/"],
                   check=True, timeout=_t(600))    # robots/: robot plugin submodules (bmkgen/robot_api.py)
    subprocess.run(["scp", "-q", str(jf), f"{h['ssh']}:{rj}"], check=True, timeout=_t(120))
    gpus = [str(g) for g in h.get("gpus") or [0] if str(g) not in {str(x) for x in h.get("forbidden_gpus") or []}]
    # job `slot` takes the slot-th least used GPU (round robin): the usage is read before the jobs load, so a plain
    # min() put every parallel job on the same GPU (12-10 rd_tabletop: 4 jobs on gpu4 GPU 3, 3 hit the 3600 s timeout).
    # The order is read ONCE per host and run: re-sorted per job, the GPUs the earlier jobs had just loaded moved to the
    # back and a later slot landed on them again (12-14 review)
    ok_ = (h["ssh"], tuple(gpus))
    if ok_ not in _GPU_ORDER:
        q = subprocess.run(["ssh", h["ssh"], "nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=_t(120))
        used = {ln.split(",")[0].strip(): float(ln.split(",")[1]) for ln in q.stdout.splitlines() if "," in ln}
        _GPU_ORDER[ok_] = sorted(gpus, key=lambda g: used.get(g, 1e9))
    order = _GPU_ORDER[ok_]
    gpu = order[slot % len(order)] if order else "0"
    genie = f"{h['genie_versions']}/{vid}"
    log(f"videos: {name} (hostenv) GPU {gpu}, genie {genie}")
    views = os.environ.get("BMKGEN_VIDEO_VIEWS") or ""
    vpre = f"BMKGEN_VIDEO_VIEWS={views} " if views else ""      # forwarded to the host job (12-13)
    return ["ssh", h["ssh"], f"cd {code} && BMKGEN_GENIE_ROOT={genie} CUDA_VISIBLE_DEVICES={gpu} {vpre}"
                             f"{h['isaac_python']} -m bmkgen.render_replay {rj}"], h


def _fetch_back(h: dict, rows: List[dict], log=print) -> int:
    """copy the videos (+ receipts) a hostenv job wrote under the host's assets root back to the workstation run dirs"""
    # one file per rsync, several at once: the cloud -> workstation direction is per-flow limited (measured
    # 12-14 pulling 16 MB from devbox4: 21.2 KB/s on one stream, 67.9 on four, 112.1 on eight), so a batch of
    # videos comes back about as many times faster as there are files. A single large .mp4 is still one
    # stream - rsync cannot split a file. --partial so a transfer that times out resumes.
    pairs = []
    for r in rows:
        ws = str(r["video"])
        remote = next((hp + ws[len(wp):] for wp, hp in (h.get("path_map") or []) if ws.startswith(wp)), None)
        if remote is None:
            continue
        for suf in (".mp4", ".json"):
            src, dst = remote[: -len(".mp4")] + suf, ws[: -len(".mp4")] + suf
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            pairs.append((src, dst, suf))

    def one(pair):
        src, dst, suf = pair
        rc = subprocess.run(["rsync", "-a", "--partial", "--timeout=600", f"{h['ssh']}:{src}", dst],
                            capture_output=True, text=True,
                            timeout=int(os.environ.get("BMKGEN_PULL_TIMEOUT") or 1800)).returncode
        return int(rc == 0 and suf == ".mp4")

    streams = max(1, int(os.environ.get("BMKGEN_RSYNC_STREAMS") or 4))
    if pairs and streams > 1:
        import concurrent.futures as _cf
        with _cf.ThreadPoolExecutor(max_workers=min(streams, len(pairs))) as ex:
            n = sum(ex.map(one, pairs))
    else:
        n = sum(one(x) for x in pairs)
    log(f"videos: fetched {n}/{len(rows)} video(s) back from {h.get('ssh')}")
    return n


def _pull_states(rows: List[dict], log=print) -> int:
    """--on local: copy the hook dirs (states.jsonl / snapshots.jsonl / meta) of remote episodes from the sim host into
    the workstation run dirs, so the local container renders them; rows switch to where=local"""
    from . import sitecfg
    hour = time.localtime().tm_hour
    if 9 <= hour < 21:
        log("videos: warning - rendering on the GPU workstation during the day (site rule: 21:00-09:00 only)")
    name = os.environ.get("BMKGEN_SIMHOST") or (sitecfg.accept_host() or "").split(",")[0]
    h = sitecfg.host(name) if name and name != "local" else {}
    n = 0
    for r in rows:
        if r["where"] != "remote" or not h.get("ssh"):
            continue
        ws = str(r["hook"])
        remote = next((hp + ws[len(wp):] for wp, hp in (h.get("path_map") or []) if ws.startswith(wp)), None)
        if remote is None:
            continue
        Path(ws).mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(["rsync", "-a", f"{h['ssh']}:{remote}/", ws + "/"], capture_output=True, text=True,
                            timeout=1800).returncode
        if rc == 0 and (Path(ws) / "states.jsonl").exists():
            r["where"] = "local"
            n += 1
    log(f"videos: pulled the episode records of {n} remote episode(s) from {h.get('ssh') or '-'} for a local render")
    return n


def render(ctx, rows: List[dict], project_json: Path, speed: float, fps: int, size, parallel: int, force: bool,
           title_bar: bool = True,
           log=print) -> dict:
    """launch the render jobs (local container / 8-GPU host) and wait for them"""
    jobs_dir = ctx.out / "videos" / "_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    todo = [r for r in rows if r["where"] and (force or not Path(r["video"]).exists())]
    groups = {"local": [r for r in todo if r["where"] == "local"], "remote": [r for r in todo if r["where"] == "remote"]}
    procs, fetch = [], []
    for where, rs in groups.items():
        if not rs:
            continue
        for k, chunk in enumerate(_chunks(rs, parallel if where == "remote" else 1)):
            job = {"episodes": [{"hook": ctx.ctr(r["hook"]), "out": ctx.ctr(r["video"]), "title": title(r),
                                 "title_bar": title_bar,
                                 "task": r["genie_task"], "out_root": ctx.ctr(str(ctx.out))} for r in chunk],
                   "speed": speed, "fps": fps, "size": list(size), "force": force}
            jf = jobs_dir / f"{stamp}_{where}_{k}.json"
            jf.write_text(json.dumps(job, indent=1))
            hcmd = _hostenv_cmd(ctx, jf, stamp, log, slot=k) if where == "remote" else None
            if hcmd is not None:
                cmd, hentry = hcmd
                fetch.append((hentry, chunk))
            elif where == "remote":
                cmd = [str(REPO / "tools/sim_host_run.sh"), "-m", "bmkgen.render_replay", "run", ctx.ctr(str(project_json)),
                       "--job", ctx.ctr(str(jf))]
            else:
                cmd = [str(REPO / "tools/run_in_isaac.sh"), "-m", "bmkgen.render_replay", ctx.ctr(str(jf))]
            lf = open(jf.with_suffix(".log"), "w")
            log(f"videos: {where} job {k}: {len(chunk)} episode(s), log {jf.with_suffix('.log')}")
            env = dict(os.environ)
            if where == "remote" and not env.get("BMKGEN_SIMHOST"):     # sim_host_run.sh needs a host (12-01: empty -> exit 2)
                from . import sitecfg
                h = sitecfg.accept_host()
                env["BMKGEN_SIMHOST"] = h.split(",")[0] if h and h != "local" else "gpu4"
            procs.append((where, k, subprocess.Popen(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT, env=env), lf))
            if where == "remote" and k == 0 and len(groups["remote"]) > 1:
                time.sleep(60)          # the first call syncs the out dir / genie files; the others then find them current
    rcs = {}
    for where, k, p, lf in procs:
        rcs[f"{where}_{k}"] = p.wait()
        lf.close()
    for hentry, chunk in fetch:          # hostenv: rendered under the devbox assets root, the index reads the ws copy
        _fetch_back(hentry, chunk, log)
    return {"queued": len(todo), "jobs": rcs, "no_states": sum(1 for r in rows if not r["where"])}


def receipt(r: dict) -> dict:
    f = Path(r["video"]).with_suffix(".json")
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return {}


def write_index(ctx, rows: List[dict]) -> Path:
    vd = ctx.out / "videos"
    vd.mkdir(parents=True, exist_ok=True)
    items, by = [], {}
    for r in rows:
        by.setdefault(r["task_id"], []).append(r)
    n_vid = 0
    sections = []
    for tid, rs in sorted(by.items()):
        cards = []
        for r in rs:
            rec = receipt(r)
            have = Path(r["video"]).exists()
            n_vid += have
            rel = os.path.relpath(r["video"], vd)
            verdict = "成功" if r["ok"] else "失败"
            cls = "ok" if r["ok"] else "bad"
            info = []
            if rec.get("sim_s") is not None:
                info.append(f"仿真 {rec['sim_s']} s，视频 {rec.get('video_s', '?')} s（x{rec.get('speed', '?')}）")
            if rec.get("end_reason"):
                info.append(f"结束原因 {html.escape(str(rec['end_reason']))}")
            if rec.get("grip_err_max_m") is not None:
                info.append(f"回放误差（夹爪中心）最大 {rec['grip_err_max_m'] * 1000:.1f} mm")
            if rec.get("error"):
                info.append(f"渲染失败：{html.escape(rec['error'][:200])}")
            body = (f'<video controls preload="none" src="{html.escape(rel)}"></video>' if have else
                    f'<div class="none">{"无视频（状态记录不在本机 / 多卡 GPU 仿真机）" if not r["where"] else "未渲染"}</div>')
            cards.append(f'<div class="card"><div class="h"><b>{html.escape(r["layout"])}</b> <span class="{cls}">{verdict}</span></div>'
                         f'{body}<div class="m">{"<br>".join(info)}</div></div>')
            items.append({**r, "receipt": rec, "have_video": have})
        sections.append(f'<section><h2>{html.escape(tid)}</h2><div class="grid">{"".join(cards)}</div></section>')
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BMK videos</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--card:#f5f5f7;--ok:#1a7f37;--bad:#c62828}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mut:#999;--card:#1c1c1e;--ok:#5fd27a;--bad:#ff7b72}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px}}
h1{{font-size:22px}} h2{{font-size:15px;margin:24px 0 8px;word-break:break-all}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}}
.card{{background:var(--card);border-radius:10px;padding:10px}} video{{width:100%;border-radius:6px;background:#000}}
.ok{{color:var(--ok)}} .bad{{color:var(--bad)}} .m{{color:var(--mut);font-size:12px;margin-top:6px}} .none{{padding:40px;text-align:center;color:var(--mut)}}
</style></head><body><h1>BMK 回放视频 · {html.escape(ctx.p.name)}</h1>
<p>{len(by)} 个任务、{len(rows)} 个 episode，有视频 {n_vid} 个。每个视频左边是跟拍视角，右边是机器人头部相机；画面按记录的状态逐帧还原（不重新仿真），
标题栏写着时间、夹爪开合和这一回合的判定结果。生成：{time.strftime('%Y-%m-%d %H:%M')}，命令 <code>python -m bmkgen.cli videos</code>。</p>
{''.join(sections)}</body></html>"""
    (vd / "index.html").write_text(page, encoding="utf-8")
    (vd / "index.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    return vd / "index.html"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="bmkgen videos", description=__doc__.split("\n")[0])
    ap.add_argument("project")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--per-task", type=int, default=1)
    ap.add_argument("--no-failures", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pick", help="json file {task: [layout, ...]}: only these layouts (accept: the BMK's layouts)")
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--no-title-bar", dest="title_bar", action="store_false",
                    help="no debug bar burnt into the frame (the video a person watches)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--size", type=int, nargs=2, default=[960, 720])
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--on", choices=("auto", "local"), default="auto",
                    help="auto: render where the states are (sim host for devbox runs); local: copy the episode records "
                         "from the sim host and render in this workstation's container (GPU workstation: evenings only)")
    a = ap.parse_args(argv)
    from .pipeline import Ctx, Project
    ctx = Ctx(Project.load(a.project), llm_enabled=False)
    pick = json.loads(Path(a.pick).read_text()) if a.pick else None
    rows = select(collect(ctx, a.tasks, pick), a.per_task, not a.no_failures, a.all)
    if a.on == "local" and not a.dry_run and not a.index_only:
        _pull_states(rows)
    where = {k: sum(1 for r in rows if r["where"] == k) for k in ("local", "remote", None)}
    print(f"videos: {len(rows)} episode(s) selected (local {where['local']}, remote {where['remote']}, no states {where[None]})")
    if a.dry_run:
        for r in rows:
            print(f"  {'ok ' if r['ok'] else 'BAD'} {r['where'] or '-':5s} {r['task_id']} {r['layout']}"
                  f"{'  [video]' if Path(r['video']).exists() else ''}")
        return 0
    rc = 0
    if not a.index_only and rows:
        pj = ctx.out / "project.used.json"
        if not pj.exists():          # written by local Isaac stages only; every Isaac stage ran remote (12-01 mk_store)
            pj.write_text(json.dumps(ctx.p.raw, ensure_ascii=False, indent=1, default=str))
            print(f"videos: wrote {pj} (no local Isaac stage had written it)")
        res = render(ctx, rows, pj, a.speed, a.fps, a.size, a.parallel, a.force, a.title_bar)
        print(f"videos: {json.dumps(res)}")
        rc = 0 if all(v == 0 for v in res["jobs"].values()) else 1
    idx = write_index(ctx, rows)
    n = sum(1 for r in rows if Path(r["video"]).exists())
    print(f"videos: {n}/{len(rows)} with video -> {idx}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
