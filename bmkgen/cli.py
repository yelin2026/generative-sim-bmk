"""bmkgen command line.

    python -m bmkgen.cli run projects/kosmo_teahouse.yaml            # whole pipeline (skips cached / provided stages)
    python -m bmkgen.cli run P.yaml --only s3_robot --force s3_robot # one stage
    python -m bmkgen.cli run P.yaml --until s5_layout --llm off      # code-only, stop after layouts
    python -m bmkgen.cli status P.yaml                               # stage table + open review items
    python -m bmkgen.cli review P.yaml                               # print the review queue
    python -m bmkgen.cli run P.yaml --yes                            # start simulator stages without the confirmation stop
    python -m bmkgen.cli regress P.yaml [--set-baseline]             # rerun what changed, compare with the saved baseline
    python -m bmkgen.cli tmax P.yaml                                 # apply s9's calibrated t_max to cards / manifest / genie
    python -m bmkgen.cli batch run P.yaml --stages s7 s8 s9          # s7/s8/s9 on the 8-GPU host slots as a queue (tools/sim_batch.py)
    python -m bmkgen.cli accept P.yaml --detach                      # unattended acceptance: s0-s6, batch, s10/s11, summary
    python -m bmkgen.cli accept P.yaml --resume --detach             # continue it after a reboot / kill
    python -m bmkgen.cli state check|rebuild|adopt P.yaml [stages]   # state.json recovery (bmkgen/state_tools.py)
    python -m bmkgen.cli phys-compare P.yaml [--ref <out dir>]       # asset vs direct-LLM vs material-vote physics (s1 audit)
    python -m bmkgen.cli sim-version P.yaml                          # genie_sim / G2 control version (id, commit, dirty files)
    python -m bmkgen.cli replica-check P.yaml [--n 16] [--out f]     # s5 host planner replica vs genie expand agreement
    python -m bmkgen.cli videos P.yaml [--all] [--tasks ..]          # replay videos of the s8 episodes + videos/index.html
    python -m bmkgen.cli bmk-report P.yaml [P2.yaml ..] [--dest DIR]   # what each BMK is: instruction, rules, videos, commands
    python -m bmkgen.cli export P.yaml [--select all] [--variants] [--install]   # evaluation package for evaluate_sim_bmk (bmkgen/export_eval.py)
    python -m bmkgen.cli eval P.yaml [--report [RUN_ID]]       # evaluate the BMK: package, install, bmk.sh run / report (bmkgen/eval_bmk.py)
"""
import argparse
import json
import sys
from pathlib import Path


def _robot_export(a):
    """evaluation packages of robot plugins that do not run in genie_sim (RobotPlugin.export; G1: bmkgen-eval-g1/1,
    R1 Pro: bmkgen-eval-r1pro/1), one package per task. None = genie (export_eval)"""
    from . import robot_api
    from .pipeline import Ctx, Project
    p = Project.load(a.project)
    r = p.robot or {}
    plug = robot_api.stage_plugin(r)
    if plug is None:
        return None
    build = lambda tid: plug.export(a.project, tid, max_layouts=a.max_layouts or 5, dest=a.dest or "")      # noqa: E731
    ctx = Ctx(p, llm_enabled=False)
    tf = ctx.art / "s4_tasks" / "tasks.json"
    tids = [t["task_id"] for t in json.loads(tf.read_text())] if tf.exists() else []
    if not tids:
        print(f"no tasks in {tf}", file=sys.stderr)
        return 1
    bad = 0
    for tid in tids:
        try:
            build(tid)
        except Exception as e:  # noqa: BLE001 - a task without an accepted layout: the others still export
            print(f"[export] {tid}: {type(e).__name__}: {e}", file=sys.stderr)
            bad += 1
    return 0 if bad < len(tids) else 1


def _mech_physics():
    from .mechanism import PHYSICS
    return PHYSICS


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["batch"]:                    # 8-GPU host batch driver (tools/sim_batch.py), its own arguments
        import importlib.util
        spec = importlib.util.spec_from_file_location("sim_batch", Path(__file__).resolve().parents[1] / "tools" / "sim_batch.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.exit(mod.main(argv[1:]))
    if argv[:1] == ["accept"]:                   # unattended acceptance (bmkgen/accept.py), its own arguments
        from . import accept
        sys.exit(accept.main(argv[1:]))
    if argv[:1] == ["sim-version"]:              # bmkgen/sim_version.py describe
        from . import sim_version
        sys.exit(sim_version.main(["describe", *argv[1:]]))
    if argv[:1] == ["replica-check"]:            # bmkgen/sim_regress.py
        from . import sim_regress
        sys.exit(sim_regress.main(argv[1:]))
    if argv[:1] == ["bmk-report"]:               # BMK report (bmkgen/bmk_report.py)
        from . import bmk_report
        sys.exit(bmk_report.main(argv[1:]))
    if argv[:1] == ["videos"]:                   # replay videos (bmkgen/videos.py, bmkgen/render_replay.py)
        from . import videos
        sys.exit(videos.main(argv[1:]))
    if argv[:1] == ["state"]:                    # state.json recovery (bmkgen/state_tools.py)
        from . import state_tools
        sys.exit(state_tools.main(argv[1:]))
    ap = argparse.ArgumentParser(prog="bmkgen")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("project")
    r.add_argument("--only", nargs="*")
    r.add_argument("--force", nargs="*")
    r.add_argument("--until")
    r.add_argument("--llm", choices=["on", "off"])
    r.add_argument("--yes", action="store_true", help="confirm the run manifest (simulator episodes) without stopping")
    g = sub.add_parser("regress")
    g.add_argument("project")
    g.add_argument("--set-baseline", action="store_true")
    g.add_argument("--yes", action="store_true")
    g.add_argument("--until")
    s = sub.add_parser("status")
    s.add_argument("project")
    v = sub.add_parser("review")
    v.add_argument("project")
    t = sub.add_parser("tmax")
    t.add_argument("project")
    from . import eval_bmk
    eval_bmk.add_parser(sub)                     # eval: package -> install -> evaluate_sim_bmk run / report
    x = sub.add_parser("export", help="evaluation package for evaluate_sim_bmk (bmkgen/export_eval.py)")
    x.add_argument("project")
    x.add_argument("--select", choices=["passed", "all"], default="passed",
                   help="passed: only layouts whose reference solution succeeded (default); all: every layout")
    x.add_argument("--variants", action="store_true", help="also the s10 evaluation variants (manifest_variants.json)")
    x.add_argument("--dest", help="package directory (default <out>/eval_package)")
    x.add_argument("--no-tar", action="store_true")
    x.add_argument("--per-task", action="store_true", help="one package (= one BMK) per task")
    x.add_argument("--max-layouts", type=int, help="at most N base layouts per task (the first passing ones)")
    x.add_argument("--pick", help="json file {task: [layout, ...]}: only these base layouts (written by accept)")
    x.add_argument("--install", action="store_true", help="install into this machine's evaluate_sim_bmk / genie_sim / assets")
    m = sub.add_parser("mechanism", help="new mechanism or one more instance of a family? (bmkgen/mechanism.py)")
    m.add_argument("project", nargs="?", help="project yaml: audit its output dir")
    m.add_argument("--card", help="classify a requirement BEFORE any sim: its judge card")
    m.add_argument("--physics", default="rigid", choices=list(_mech_physics()), help="with --card")
    m.add_argument("--shape", default="", help="with --card: the asset / cloth shape, for the assumption checks")
    m.add_argument("--want", type=int, default=3, help="layouts this project wants per BMK (default 3)")
    m.add_argument("--families", action="store_true", help="the registry: every family and its empty slots")
    pb = sub.add_parser("playbook", help="what working a hinged door on this robot has taught us")
    pb.add_argument("--family", help="hinge, ... (the general rules are always included)")
    pb.add_argument("--json", action="store_true")
    hp = sub.add_parser("hinge-plan", help="agent-proposed designs for an open-put-close task, scored by the cheap checks")
    hp.add_argument("project")
    hp.add_argument("--task")
    hp.add_argument("-n", type=int, default=5)
    hp.add_argument("--out")
    hp.add_argument("--json", action="store_true")
    lc = sub.add_parser("layout-check", help="can this articulated put-away layout work, and what must change")
    lc.add_argument("project")
    lc.add_argument("--task")
    lc.add_argument("--json", action="store_true")
    pr = sub.add_parser("probe", help="read-only probes for debugging a layout (bmkgen/probe.py)")
    pr.add_argument("rest", nargs=argparse.REMAINDER)
    d = sub.add_parser("door-check", help="openable container: handle / cavity / grasp admissibility (bmkgen/door_card.py)")
    d.add_argument("usd", nargs="+")
    d.add_argument("--joint")
    d.add_argument("--item-h", type=float, help="item height (m)")
    d.add_argument("--item-w", type=float, help="item width (m)")
    d.add_argument("--json", action="store_true")
    c = sub.add_parser("phys-compare")
    c.add_argument("project")
    c.add_argument("--ref", help="another output dir whose s1b values are added as a column")
    a = ap.parse_args(argv)

    from .pipeline import STAGES, Project, run
    if a.cmd == "run":
        res = run(a.project, only=a.only, force=a.force, until=a.until,
                  llm=None if a.llm is None else a.llm == "on", yes=a.yes)
        sys.exit(0 if all(v in ("ok", "cached", "provided") for v in res.values()) else 1)
    if a.cmd == "regress":
        sys.exit(regress(a.project, a.set_baseline, a.yes, a.until))
    if a.cmd == "mechanism":
        from . import mechanism as mech
        if a.families:
            reg = mech.families()
            for card in sorted(reg):
                f = reg[card]
                miss = [x for x in ("motion", "predicate", "zone") if not f.get(x)]
                miss += ([] if f["knobs"] else ["knobs"]) + ([] if f["gate"] else ["gate"])
                print("%-18s templates=%-3d knobs=%-2d gates=%-26s missing=%s"
                      % (card, len(f["templates"]), len(f["knobs"]), ",".join(f["gates"])[:26], ",".join(miss) or "-"))
            sys.exit(0)
        if a.card:
            res = mech.classify(a.card, a.physics, a.shape)
            print(mech.report_md(res, "classify"))
            sys.exit(0 if res["verdict"] in ("covered", "unchecked") else 1)
        if not a.project:
            print("give a project to audit, or --card to classify, or --families", file=sys.stderr)
            sys.exit(2)
        from .pipeline import Ctx
        ctx = Ctx(Project.load(a.project), llm_enabled=False)
        res = mech.audit(ctx.out, want=a.want)
        print(mech.report_md(res, "audit"))
        print("written:", mech.write(ctx.out, res, "audit"))
        sys.exit(0 if not res["new_mechanism_suspected"] else 1)
    if a.cmd == "tmax":
        from .pipeline import Ctx
        from .stages import s9_judge
        done = s9_judge.apply_t_max(Ctx(Project.load(a.project), llm_enabled=False))
        print(json.dumps(done, indent=1))
        sys.exit(0)
    if a.cmd == "eval":
        sys.exit(eval_bmk.run(a))
    if a.cmd == "export":
        from . import export_eval
        pick = json.loads(Path(a.pick).read_text()) if a.pick else None
        other = _robot_export(a)          # G1 / robot plugins (R1 Pro): their own package format, one per task
        if other is not None:
            sys.exit(other)
        if a.per_task:
            infos = export_eval.build_per_task(a.project, select=a.select, variants=a.variants, dest=a.dest, tar=not a.no_tar,
                                               max_layouts=a.max_layouts, pick=pick)
            sys.exit(max([export_eval.install_local(a.project, i) for i in infos] or [0]) if a.install else (0 if infos else 1))
        info = export_eval.build(a.project, select=a.select, variants=a.variants, dest=a.dest, tar=not a.no_tar, max_layouts=a.max_layouts,
                                 pick=pick)
        sys.exit(export_eval.install_local(a.project, info) if a.install else 0)
    if a.cmd == "playbook":
        from . import playbook
        sys.exit(playbook.main((["--family", a.family] if a.family else []) + (["--json"] if a.json else [])))
    if a.cmd == "hinge-plan":
        from . import hinge_agent
        argv2 = [a.project] + (["--task", a.task] if a.task else []) + ["-n", str(a.n)] \
                + (["--out", a.out] if a.out else []) + (["--json"] if a.json else [])
        sys.exit(hinge_agent.main(argv2))
    if a.cmd == "layout-check":
        from . import layout_check
        sys.exit(layout_check.main([a.project] + (["--task", a.task] if a.task else []) + (["--json"] if a.json else [])))
    if a.cmd == "probe":
        from . import probe
        sys.exit(probe.main(a.rest))
    if a.cmd == "door-check":
        from . import door_card
        argv2 = list(a.usd) + (["--joint", a.joint] if a.joint else []) + \
                (["--item-h", str(a.item_h)] if a.item_h is not None else []) + \
                (["--item-w", str(a.item_w)] if a.item_w is not None else []) + (["--json"] if a.json else [])
        sys.exit(door_card.main(argv2))
    if a.cmd == "phys-compare":
        from .phys_compare import compare
        from .pipeline import Ctx
        compare(Ctx(Project.load(a.project)), a.ref)
        sys.exit(0)
    p = Project.load(a.project)
    out = Path(p.out)
    state = json.loads((out / "state.json").read_text()) if (out / "state.json").exists() else {}
    items = json.loads((out / "review.json").read_text()) if (out / "review.json").exists() else []
    if a.cmd == "status":
        for n in STAGES:
            st = state.get(n, {})
            print(f"{n:14s} {st.get('status', '-'):9s} {st.get('sec', ''):>7} {st.get('error', '')}")
        open_ = [i for i in items if not i.get("decision")]
        print(f"review: {len(open_)} open ({sum(1 for i in open_ if i['blocking'])} blocking) of {len(items)}")
    else:
        for i in items:
            mark = i.get("decision") or ("BLOCKING" if i["blocking"] else "open")
            print(f"[{mark}] {i['id']} ({i['stage']}, {i['source']}): {i['question']}\n    proposed: {json.dumps(i['proposed'], ensure_ascii=False)[:300]}")


def _metrics(state: dict) -> dict:
    """the numbers a regression compares per stage (status + the counts the stages report)"""
    keys = ("tasks", "candidates", "mobile", "kept", "dropped", "variants", "eval_genie_tasks", "files", "placement_cards")
    out = {}
    for n, st in state.items():
        if n.startswith("_"):
            continue
        r = st.get("result") or {}
        out[n] = {"status": st.get("status"), **{k: r[k] for k in keys if k in r}}
        for k in ("layouts", "accepted"):
            if isinstance(r.get(k), dict):
                out[n][k + "_ok"] = sum(1 for v in r[k].values() if v is True or (isinstance(v, int) and v >= 5))
    return out


def regress(project: str, set_baseline: bool, yes: bool, until=None) -> int:
    """rerun only what changed (stage input hashes), then compare stage metrics with <out>/regress_baseline.json"""
    from .pipeline import Project, run
    p = Project.load(project)
    out = Path(p.out)
    run(project, yes=yes, until=until)
    state = json.loads((out / "state.json").read_text())
    cur = _metrics(state)
    bpath = out / "regress_baseline.json"
    if set_baseline or not bpath.exists():
        bpath.write_text(json.dumps(cur, indent=1, ensure_ascii=False))
        print(f"baseline saved: {bpath}")
        return 0
    base = json.loads(bpath.read_text())
    worse = 0
    for n in sorted(set(base) | set(cur), key=lambda x: (x not in cur, x)):
        b, c = base.get(n, {}), cur.get(n, {})
        if b == c:
            continue
        diffs = {k: (b.get(k), c.get(k)) for k in set(b) | set(c) if b.get(k) != c.get(k)}
        bad = (b.get("status") in ("ok", "cached", "provided") and c.get("status") not in ("ok", "cached", "provided")) or any(
            isinstance(x, (int, float)) and isinstance(y, (int, float)) and y < x for k, (x, y) in diffs.items() if k != "dropped")
        worse += bad
        print(f"{'WORSE' if bad else 'changed':8s} {n}: " + ", ".join(f"{k} {x} -> {y}" for k, (x, y) in sorted(diffs.items())))
    print("regression: " + ("FAIL (%d stages worse)" % worse if worse else "OK"))
    return 1 if worse else 0


if __name__ == "__main__":
    main()
