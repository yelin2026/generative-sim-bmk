"""Offline benchmark of bmkgen.traj_reuse (genie python): per task, plan the source layout fresh and record its
branch as a library entry; plan every other layout fresh and with the library; times and validity.
  geniesim python: PYTHONPATH=<repo> python3 tools/bench_traj_reuse.py <plans root (s6_build)> <out.json> --scene <scene.usd> --procs 64 [--plan-timeout 300]
Also used for the plan-timeout measurement: --fresh-only plans every layout fresh and records the time."""
import argparse
import contextlib
import io
import json
import multiprocessing as mp
import signal
import sys
import time
from pathlib import Path

A = None


class TO(BaseException):
    pass


def _alarm(*_):
    raise TO()


def timed(fn, limit):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(limit))
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = fn()
        return True, r, round(time.time() - t0, 2), ""
    except TO:
        return False, None, round(time.time() - t0, 2), "timeout"
    except Exception as e:  # noqa: BLE001
        return False, None, round(time.time() - t0, 2), f"{type(e).__name__}: {e}"[:160]
    finally:
        signal.alarm(0)


def one_task(td):
    from bmkgen import primitives as PR, traj_reuse as TR
    plans = sorted(Path(td).glob("L*_plan.json"))
    if A.variants:                       # source = the base layout L4, targets = its first n s10 variants
        plans = [Path(td) / "L4_plan.json"] + sorted(Path(td).glob("L4_s*_plan.json"))[:A.variants]
        plans = [p for p in plans if p.exists()]
    else:
        plans = [p for p in plans if "_s" not in p.name]
    out = []
    if A.fresh_only:
        for pf in plans:
            plan = json.loads(pf.read_text())
            ok, st, sec, err = timed(lambda: PR.expand(plan, log=lambda m: None), A.plan_timeout)
            out.append({"task": Path(td).name, "layout": plan["layout"], "fresh_ok": ok, "fresh_s": sec, "err": err})
        return out
    lib, src = [], None
    for pf in plans:                     # the first layout that plans fresh is the source (as s8: first success)
        plan = json.loads(pf.read_text())
        logs = []
        if A.reuse_only and lib:         # fresh times come from an earlier run of the same plans
            ok, st, sec, err = None, None, None, "skipped"
        else:
            ok, st, sec, err = timed(lambda: PR.expand(plan, log=logs.append), A.plan_timeout)
        out.append({"task": Path(td).name, "layout": plan["layout"], "role": "source" if ok and not lib else "fresh",
                    "fresh_ok": ok, "fresh_s": sec, "err": err})
        if ok and not lib:
            lib = [TR.record(plan, st, logs, plan["layout"], plan["task_id"])]
            src = plan["layout"]
            continue
        if lib:
            ev = {}
            ok2, st2, sec2, err2 = timed(lambda: TR.expand(plan, lib, log=lambda m: None, event=lambda **k: ev.update(k)),
                                         A.plan_timeout)
            out[-1].update(source=src, reuse_ok=ok2, reuse_s=sec2, reuse_err=err2, reused=ev.get("reused"),
                           reuse_tried=[b.get("tried") for b in ev.get("blocks", [])])
    return out


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--scene", default="")
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--plan-timeout", type=float, default=600)
    ap.add_argument("--fresh-only", action="store_true")
    ap.add_argument("--variants", type=int, default=0)
    ap.add_argument("--reuse-only", action="store_true")
    A = ap.parse_args()
    from bmkgen import primitives as PR
    if A.scene:
        PR.SCENE = PR.SceneCloud.cached(A.scene, log=print)
    tasks = sorted(str(d) for d in Path(A.root).iterdir() if d.is_dir())
    t0 = time.time()
    res = []
    with mp.get_context("fork").Pool(min(A.procs, len(tasks))) as pool:
        for r in pool.imap_unordered(one_task, tasks):
            res += r
            print(f"{len(res)} plans, {time.time() - t0:.0f} s", flush=True)
    Path(A.out).write_text(json.dumps(res, indent=1))
    print("wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
