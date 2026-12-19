"""generative-sim-bmk -> evaluate_sim_bmk: the evaluation package (format bmkgen-eval/1).

    python -m bmkgen.cli export projects/my_scene.yaml                 # layouts whose reference solution succeeded
    python -m bmkgen.cli export P.yaml --select all --variants         # every layout + the s10 evaluation variants
    python -m bmkgen.cli export P.yaml --install                       # also install into this machine's evaluate_sim_bmk
    python -m bmkgen.cli export P.yaml --per-task                      # one package (= one BMK) per task:
                                                                       # <out>/eval_package/<task_id>/, configs/bmkgen/<project>__<task_id>/

The pipeline already runs genie_sim with evaluate_sim_bmk's judge hook (bmkgen/sim_launch.py wraps
bmk/adapters/geniesim_launch.py), so the tasks it builds are evaluate_sim_bmk tasks. What evaluate_sim_bmk's runner
(tools/bmk.sh run -> tools/kosmo/p110_a2a_batch.sh / p110_a2a_episode.sh) needs on the machine that runs it:

  repo/configs/bmkgen/<project>/manifest.json      one entry per (task, layout), the runner's MANIFEST: task, layout,
                                                   spec (judge card), contract (asset contract), bindings, platform,
                                                   instruction, robot start, gripper_force, stepout_scale, objects,
                                                   ref (this pipeline's reference-solution result); paths relative to
                                                   the evaluate_sim_bmk checkout
  repo/configs/bmkgen/<project>/cards/<task_id>.yaml   judge cards (s4, t_max calibrated by s9 when applied)
  repo/configs/bmkgen/<project>/contract.yaml      asset contract of the generated objects (the judge finds them by it)
  genie_sim/<rel>                                  genie_sim task files bmkgen_<project>_* (relative to genie_sim root)
  genie_sim_registry/robot_init_states.block.py    the project's marked block of genie's robot_init_states.py (each
                                                   task's initial robot state); the installer splices it in like s6 does
  genie_sim_assets/<out rel>/...                   task scene USDs + object physics / annotation / ingest layers they
                                                   reference (relative to the assets root = /geniesim_assets)
  BMK_PACKAGE.json, SHA256SUMS                     description (requires: base assets the scenes reference that are
                                                   not in the package and must exist there) and checksums

evaluate_sim_bmk installs it with `bash tools/bmk.sh install-bmk <package>` (tools/bmk_package.py) and runs it with
`MANIFEST=configs/bmkgen/<project>/manifest.json bash tools/bmk.sh run "<deadline>"`.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FORMAT = "bmkgen-eval/1"
PKG_DIR = "eval_package"
# genie_sim task registry: s6 appends one marked block per project (bmkgen/genie_task.update_init_states); genie
# reads each task's initial robot state from it (base_env: TASK_INFO_DICT), so the block travels with the package
REGISTRY_REL = "source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/robot_init_states.py"
TEXT = (".usda", ".json", ".yaml", ".yml", ".txt")
_REF = re.compile(r"@([^@\n]+)@")                       # USD asset paths
_CTR = re.compile(r"(/geniesim_assets/[^\"'@\s,\]\)]+)")   # container paths written in genie configs / USD


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _roots(p) -> Tuple[Path, Path]:
    """(assets root, genie_sim root) on this machine: the host sides of the project's path_map entries for
    /geniesim_assets and /workspace (sitecfg puts them there), else the site paths"""
    assets = genie = None
    out = str(getattr(p, "out", "") or "")
    for host, ctr in p.path_map:
        if ctr.rstrip("/") == "/geniesim_assets":
            # several host roots may stand for it (a merged root plus the shared library): the one the project's out dir
            # is in. The last one won, every file counted as outside and the package was empty (12-16 hotel lobby)
            if assets is None or not (out and out.startswith(str(assets).rstrip("/") + "/")):
                assets = Path(host)
        elif ctr.rstrip("/") == "/workspace":
            genie = Path(host)
    genie = Path(p.external.get("genie_sim") or genie or "")
    if assets is None:
        from . import sitecfg
        assets = Path(sitecfg.load()["paths"]["assets_root"])
    return assets, genie


def _ref_results(art: Path) -> Dict[Tuple[str, str], dict]:
    """(task_id, layout) -> {"ok", "duration_s"} of the reference solution: s9's per-task record (counts every layout,
    multi-host safe), else s8's summaries"""
    res = {}
    for f in sorted((art / "s9_judge" / "tasks").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        for lay, v in (d.get("oracle") or {}).items():
            res[(f.stem, lay)] = {"ok": bool(v.get("ok")), "duration_s": v.get("duration_s"), "source": "s9",
                                  **({"reference": v["reference"]} if v.get("reference") else {})}
    for f in sorted((art / "s8_oracle").glob("*/*_summary.json")):
        lay = f.name[:-len("_summary.json")]
        if (f.parent.name, lay) in res:
            continue
        try:
            d = json.loads(f.read_text())
        except ValueError:
            continue
        res[(f.parent.name, lay)] = {"ok": bool(d.get("ok")), "duration_s": d.get("duration_s"), "source": "s8",
                                     **({"reference": d["reference"]} if d.get("reference") else {})}
    return res


class _Closure:
    """files under the project's out dir that the genie task files reference (followed through USD layers), and the
    referenced files outside it (base assets the evaluating machine must already have)"""

    def __init__(self, assets: Path, out: Path):
        self.assets, self.out = assets.resolve(), out.resolve()
        self.inside: Dict[Path, None] = {}
        self.outside: Dict[str, None] = {}

    def host(self, ref: str, base: Path) -> Optional[Path]:
        ref = ref.split("[", 1)[0].strip()      # USD @path[target]@ / anchors
        if not ref or "://" in ref:
            return None
        if ref.startswith("/geniesim_assets/"):
            return self.assets / ref[len("/geniesim_assets/"):]
        if os.path.isabs(ref):
            return Path(ref)
        return Path(os.path.normpath(str(base.parent / ref)))

    def add(self, p: Path, referrer: str = ""):
        p = Path(os.path.normpath(str(p)))
        try:
            p.relative_to(self.out)
        except ValueError:
            try:
                self.outside[str(p.relative_to(self.assets))] = None
            except ValueError:
                self.outside[str(p)] = None
            return
        if p in self.inside:
            return
        if not p.is_file():
            raise FileNotFoundError(f"{p} (referenced by {referrer or 'the manifest'}) is missing")
        self.inside[p] = None
        if p.suffix in TEXT:
            self.scan(p)

    def scan(self, f: Path):
        """USD @asset paths@ (relative to the file or /geniesim_assets/...), container paths, and paths relative to the
        assets root that start with the out dir (genie eval_tasks: "bmkgen_out/<project>/scenes/...")"""
        txt = f.read_text(errors="replace")
        hosts = [self.host(r, f) for r in _REF.findall(txt)]
        hosts += [self.assets / r[len("/geniesim_assets/"):] for r in _CTR.findall(txt)]
        try:
            rel_out = str(self.out.relative_to(self.assets))
        except ValueError:
            rel_out = None
        if rel_out:
            hosts += [self.assets / r for r in re.findall(r"(?<![\w/])" + re.escape(rel_out) + r"/[^\"'@\s,\]\)]+", txt)]
        for h in hosts:
            if h is not None:
                self.add(h, str(f))


def _code_version(repo: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def package_t_max(art: Path, entries: list, pdir: Path, cal: dict, log=print) -> dict:
    """t_max of each packaged task from the reference runs of the base layouts IN THE PACKAGE (s9's calibrated t_max
    covers every accepted layout of the task, also those --pick / --max-layouts leave out: 12-10 HRI-1 L1, not
    packaged, ran 92.6 s and lifted the delivered t_max 110 -> 190 s). Only lowers it, never below
    s9_judge.oracle_t_max of the packaged runs (T_MAX_FACTOR x the slowest); rewrites the packaged card, problems.json
    final StepOut and the entries' t_max_steps. Returns {task_id: (s9 t_max, packaged t_max)} for the changed tasks"""
    from .stages import s9_judge as S9
    done = {}
    for tid in sorted({x["task_id"] for x in entries}):
        es = [x for x in entries if x["task_id"] == tid]
        base = [x for x in es if x["split"] == "base"]
        c = cal.get(tid) or {}
        if not base or not c.get("validated") or c.get("t_max_s") is None:
            continue
        hz = float(base[0].get("control_hz", 30.0))
        sums = []
        for x in base:
            f = art / "s8_oracle" / tid / f"{x['layout']}_summary.json"
            if not f.exists():
                sums = []
                break
            sums.append(json.loads(f.read_text()))
        if not sums:
            continue
        t, _ = S9.oracle_t_max(sums, hz)
        if t is None or t >= float(c["t_max_s"]):
            continue
        card = pdir / "cards" / f"{tid}.yaml"
        if card.exists():
            card.write_text(S9.card_with_t_max(card.read_text(), t))
        for x in es:
            steps = int(round(t * float(x.get("control_hz", 30.0))))
            x["t_max_steps"] = steps
            for pp in x.get("_pkg_problems") or []:
                pj = json.loads(Path(pp).read_text())
                for prob in pj.values():
                    for act in prob.get("Acts") or []:
                        al = act.get("ActionList") or []
                        if al and isinstance(al[-1], dict) and "StepOut" in al[-1]:
                            al[-1]["StepOut"] = steps
                Path(pp).write_text(json.dumps(pj, indent=2))
        done[tid] = (float(c["t_max_s"]), t)
        log(f"[export] {tid}: t_max {float(c['t_max_s']):.0f} s (all accepted layouts) -> {t:.0f} s (packaged layouts)")
    return done


def build_per_task(project_path: str, select: str = "passed", variants: bool = False, dest: Optional[str] = None,
                   tar: bool = True, log=print, max_layouts: Optional[int] = None, pick: Optional[dict] = None) -> List[dict]:
    """one package per task (a task = one BMK with its own manifest, card and layouts); tasks with nothing to export
    are reported and skipped"""
    from .pipeline import Ctx, Project
    out = Ctx(Project.load(project_path), llm_enabled=False).out
    man = json.loads((out / "manifest_g2m.json").read_text())
    base = Path(dest) if dest else out / PKG_DIR
    infos = []
    for tid in sorted({e["task_id"] for e in man}):
        try:
            infos.append(build(project_path, select, variants, str(base / tid), tar, log, task=tid, max_layouts=max_layouts,
                               pick=pick))
        except RuntimeError as e:
            log(f"[export] {tid}: {e}")
    return infos


def build(project_path: str, select: str = "passed", variants: bool = False, dest: Optional[str] = None,
          tar: bool = True, log=print, task: Optional[str] = None, max_layouts: Optional[int] = None,
          pick: Optional[dict] = None) -> dict:
    """write <out>/eval_package/ (+ <out>/eval_package_<project>.tar.gz); returns the BMK_PACKAGE.json content.
    task: only that task, packaged as project <project>__<task_id>; max_layouts: at most that many base layouts per task
    (the first ones in manifest order that pass `select`); pick {task: [layout, ...]}: only these base layouts (accept's
    select step: the layouts this acceptance ran or kept, so a stale passing summary of an older draw never ships)"""
    from .pipeline import Ctx, Project
    from .stages import s8_oracle as S8
    from . import rules
    p = Project.load(project_path)
    ctx = Ctx(p, llm_enabled=False)
    out, art = ctx.out, ctx.art
    assets, genie = _roots(p)
    name = p.name
    man = json.loads((out / "manifest_g2m.json").read_text())
    if variants and (out / "manifest_variants.json").exists():
        man += json.loads((out / "manifest_variants.json").read_text())
    reg_name = name                            # genie registry block of the project (s6), shared by its tasks
    if task:
        man = [e for e in man if e["task_id"] == task]
        name = f"{name}__{task}"
    ref = _ref_results(art)
    cfg = S8.ocfg(ctx)
    gf = cfg.get("gripper_force", rules.GRIPPER_FORCE_DEFAULT)   # as s8 passes it to genie (--benchmark.gripper_drive_max_force)
    cal = json.loads((art / "s9_judge" / "t_max.json").read_text()) if (art / "s9_judge" / "t_max.json").exists() else {}

    root = Path(dest) if dest else out / PKG_DIR
    if root.exists():
        shutil.rmtree(root)
    rel = Path("configs") / "bmkgen" / name
    pdir = root / "repo" / rel
    (pdir / "cards").mkdir(parents=True)
    contract = out / "contract.yaml"
    if not contract.exists():
        raise FileNotFoundError(f"{contract} missing: run s6 first")
    shutil.copy2(contract, pdir / "contract.yaml")

    clo = _Closure(assets, out)
    entries, skipped, stale = [], [], []
    for e in man:
        r = ref.get((e["task_id"], e["layout"]))
        if pick is not None and "_s" not in e["layout"] and e["layout"] not in (pick.get(e["task_id"]) or []):
            skipped.append(f"{e['task']} (not in the acceptance's pick)")
            continue
        if select == "passed" and not (r and r["ok"]):
            skipped.append(f"{e['task']} (reference solution {'failed' if r else 'not run'})")
            continue
        if max_layouts and "_s" not in e["layout"] and \
                sum(1 for x in entries if x["task_id"] == e["task_id"] and x["split"] == "base") >= max_layouts:
            skipped.append(f"{e['task']} (over --max-layouts {max_layouts})")
            continue
        genie_files = [Path(g) for g in e.get("files") or []]
        if not genie_files or not all(g.is_file() for g in genie_files):
            skipped.append(f"{e['task']} (genie task files missing)")
            continue
        card = Path(e["spec"])
        dst_card = pdir / "cards" / f"{e['task_id']}.yaml"
        if not dst_card.exists():
            shutil.copy2(card, dst_card)
        c = cal.get(e["task_id"]) or {}
        if c.get("validated") and c.get("t_max_s") is not None and f"t_max: {float(c['t_max_s'])}" not in card.read_text():
            stale.append(e["task_id"])
        pkg_problems = []
        for g in genie_files:
            d = root / "genie_sim" / g.relative_to(genie)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(g, d)
            if g.name == "problems.json":
                pkg_problems.append(d)
            if g.suffix in TEXT:
                clo.scan(g)
        for o in e.get("objects") or []:
            if o.get("usd"):
                clo.add(clo.host(o["usd"], out), e["task"])
        if e.get("scene_usd"):                  # relative to the assets root (genie_task.py), like genie's eval_tasks
            s = e["scene_usd"]
            clo.add(clo.host(s, out) if s.startswith("/") else clo.assets / s, e["task"])
        entries.append({
            "task": e["task"], "task_id": e["task_id"], "layout": e["layout"], "template": e.get("template"),
            "card_id": e.get("card_id"), "spec": str(rel / "cards" / f"{e['task_id']}.yaml"),
            "contract": str(rel / "contract.yaml"), "platform": e["platform"], "bindings": e["bindings"],
            "robot": e.get("robot"), "arm": e.get("arm"), "instruction": e.get("instruction"),
            "t_max_steps": e.get("t_max_steps"), "control_hz": e.get("control_hz", 30.0),
            "gripper_force": gf, "stepout_scale": 1, "objects": e.get("objects"), "scene_usd": e.get("scene_usd"),
            "ref": r, "split": "eval_variant" if "_s" in e["layout"] else "base",
            "source": "generative-sim-bmk", "project": name, "_pkg_problems": pkg_problems,
            # judge hook environment of the layout (BMK_HUMAN hand-over person, BMK_CLOTH FEM cloth signals): the runner
            # must set it for the episode, as s7-s9 did
            **({"hook_env": e["hook_env"]} if e.get("hook_env") else {})})
    reg = genie / REGISTRY_REL
    begin, end = f"# >>> bmkgen {reg_name}", f"# <<< bmkgen {reg_name}"
    m = re.search(rf"^{re.escape(begin)}(?=[ \t]|$).*?^{re.escape(end)}$", reg.read_text() if reg.exists() else "", re.S | re.M)
    if not m:
        raise RuntimeError(f"{reg}: no `{begin}` block (s6 writes it); rerun s6")
    (root / "genie_sim_registry").mkdir(parents=True)
    (root / "genie_sim_registry" / "robot_init_states.block.py").write_text(m.group(0) + "\n")
    if not entries:
        raise RuntimeError(f"nothing to export from {out} (select={select}): " + "; ".join(skipped[:5]))
    tmax_note = package_t_max(art, entries, pdir, cal, log)
    for x in entries:
        x.pop("_pkg_problems", None)
    (pdir / "manifest.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    # bmkgen-made assets outside the out dir (objects/bmkgen_*: FEM cloth towels bmkgen/cloth.py, posed people
    # bmkgen/human_pose.py) travel with the package: the whole asset dir, not a base asset the evaluating machine has
    # a project of the same name with another out dir rewrote the genie files (12-05 ART-1 package -> fastpath_test copy)
    own = out.name
    foreign = sorted(r for r in clo.outside if r.startswith("bmkgen_out/") and f"/{own}/" in f"/{r}")
    if foreign:
        raise RuntimeError(f"the genie task files point into another out dir of project {own}: {foreign[:3]} ... "
                           f"({len(foreign)} files). Another copy of this project overwrote them; rerun s6 of this project "
                           f"(--force s6_build) before exporting")
    for cr in [r for r in clo.outside if r.startswith("objects/bmkgen_")]:
        clo.outside.pop(cr)
        src = clo.assets / cr
        for f in sorted(src.parent.glob("*")):
            if f.is_file():
                d = root / "genie_sim_assets" / f.relative_to(clo.assets)
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, d)
    # MDL modules next to the base assets the scenes need (BEHAVIOR-1K materials use OmniGibson's omnigibson_vray_mtl.mdl,
    # not shipped with Isaac Sim; tools/fluid_prep.py copy_mdl puts it there, 12-05): they travel with the package so an
    # evaluating machine whose base assets predate them does not render those objects untextured grey
    shipped_mdl = []
    for dd in sorted({(clo.assets / r).parent for r in clo.outside if not os.path.isabs(r)}):
        for f in sorted(dd.glob("*.mdl")) + sorted(dd.glob("OMNIGIBSON_MDL_LICENSE.txt")):
            d = root / "genie_sim_assets" / f.relative_to(clo.assets)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d)
            shipped_mdl.append(str(f.relative_to(clo.assets)))
    for f in clo.inside:
        d = root / "genie_sim_assets" / f.relative_to(clo.assets)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d)

    runtime = []
    if any("BMK_CLOTH" in (x.get("hook_env") or {}) for x in entries):
        # FEM cloth: the judge signals + cloth-pin device fix live in bmkgen/cloth.py (installed by bmkgen/sim_launch.py in
        # s7-s9); the evaluator loads the shipped copy when BMK_CLOTH is set (see BMK_PACKAGE.json runtime)
        d = root / "runtime" / "bmkgen_cloth.py"
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(__file__).with_name("cloth.py"), d)
        runtime.append({"file": "runtime/bmkgen_cloth.py", "when": "hook_env BMK_CLOTH",
                        "install": "after the judge hook is patched in (geniesim_launch._patch): import the file and call "
                                   "install(); it wraps bmk.adapters.geniesim_hook.StateReader.read"})
    base = [x for x in entries if x["split"] == "base"]
    ok = sum(1 for x in base if (x["ref"] or {}).get("ok"))
    all_base = [e for e in man if "_s" not in e["layout"]]
    all_ok = sum(1 for e in all_base if (ref.get((e["task_id"], e["layout"])) or {}).get("ok"))
    sv = json.loads((out / "sim_version.json").read_text()) if (out / "sim_version.json").exists() else {}
    REPO = Path(__file__).resolve().parents[1]
    info = {
        "format": FORMAT, "project": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "manifest": str(rel / "manifest.json"), "select": select, "variants": variants,
        "tasks": len({x["task_id"] for x in entries}), "layouts": len(entries),
        "ref_success": f"{ok}/{len(base)}", "ref_success_all_layouts": f"{all_ok}/{len(all_base)}",
        # "all": every packaged layout has a successful reference solution; "off": oracle.reference_solution was off,
        # the layouts passed only the cheap checks (reach / collision, settle, offline IK plan, null policies) and
        # ref_success counts those checks, not solved episodes
        "reference_solution": "off" if base and all((x["ref"] or {}).get("reference") == "off" for x in base) else
                              ("mixed" if any((x["ref"] or {}).get("reference") == "off" for x in base) else "all"),
        "platform": sorted({x["platform"] for x in entries}), "gripper_force": gf,
        "generator": {"repo": "https://github.com/yelin2026/generative-sim-bmk", "commit": _code_version(REPO)},
        "sim_version": sv.get("id") or sv, "requires": sorted(clo.outside), "ships_mdl": shipped_mdl,
        "genie_registry": [{"file": REGISTRY_REL, "block": "genie_sim_registry/robot_init_states.block.py",
                            "begin": begin, "end": end}],
        "skipped": skipped, "t_max_not_applied": sorted(set(stale)), "t_max_packaged": tmax_note, **({"runtime": runtime} if runtime else {})}
    hand = str((p.robot or {}).get("hand") or "gripper").lower()
    if hand != "gripper":                # G2 + dexterous hand (robots/agibot_g2): genie robot cfg + robot USD on the evaluator
        ru = str((p.robot or {}).get("usd") or "")
        rrel = os.path.relpath(ru, clo.assets) if ru.startswith(str(clo.assets)) else ru
        info["hand"] = {"name": hand, "robot_cfg": (p.robot or {}).get("robot_cfg"), "robot_usd": rrel,
                        "note": "genie robot cfg in genie_sim_maxinsights (>= ae3bd24); robot USD built by "
                                "bmk-robot-agibot-g2 tools/build_g2_*.py"}
        if rrel and not os.path.isabs(rrel):
            info["requires"] = sorted(set(info["requires"]) | {rrel})
    (root / "BMK_PACKAGE.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.relative_to(root)}\n" for f in files))
    log(f"[export] {name}: {info['tasks']} tasks / {info['layouts']} layouts (reference solution {info['ref_success']}), "
        f"{len(clo.inside)} scene / asset files, {len(clo.outside)} base assets required -> {root}")
    if skipped:
        log(f"[export] skipped {len(skipped)}: " + "; ".join(skipped[:4]) + (" ..." if len(skipped) > 4 else ""))
    if stale:
        log(f"[export] s9 calibrated t_max not applied to {len(set(stale))} cards: run `python -m bmkgen.cli tmax {project_path}` and export again")
    if tar:
        tgz = (root.parent if task or dest else out) / f"eval_package_{name}.tar.gz"   # --dest: next to it, not in <out>"
        with tarfile.open(tgz, "w:gz") as t:
            t.add(root, arcname=f"eval_package_{name}")
        info["tarball"] = str(tgz)
        log(f"[export] {tgz} ({tgz.stat().st_size / 1e6:.1f} MB)")
    info["dir"] = str(root)
    if not dest:                       # the default place evaluate_sim_bmk looks in (BMK=<project> bash tools/bmk.sh run)
        try:
            info["published"] = str(publish(p, name, root, info.get("tarball"), out, log=log))
        except OSError as e:           # read-only / full assets root: the package in <out> is still there
            log(f"[export] not published to the default package dir: {e}")
    return info


def packages_dir(p) -> Path:
    """default package directory shared with evaluate_sim_bmk: <assets root>/bmk_packages (env BMKGEN_BMK_PACKAGES /
    site paths.bmk_packages override); evaluate_sim_bmk's BMK_PACKAGES defaults to the same <ASSETS_DIR>/bmk_packages"""
    env = os.environ.get("BMKGEN_BMK_PACKAGES")
    if env:
        return Path(env).expanduser()
    try:
        from . import sitecfg
        v = sitecfg.get("paths.bmk_packages")
        if v:
            return Path(str(v)).expanduser()
    except Exception:  # noqa: BLE001 - no site file: the assets root default
        pass
    assets, _ = _roots(p)
    return Path(assets) / "bmk_packages"


def publish(p, name: str, root: Path, tarball, out: Path, log=print) -> Path:
    """<packages dir>/<name>/: eval_package/ (the unpacked package, replaced), eval_package_<name>.tar.gz, the creation
    report bmk_report/ when the out dir has one, SOURCE.json (where it came from)"""
    d = packages_dir(p) / name
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / ".eval_package.part"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(root, tmp, symlinks=True)
    if (d / "eval_package").exists():
        shutil.rmtree(d / "eval_package")
    tmp.rename(d / "eval_package")
    if tarball and Path(tarball).exists():
        shutil.copy2(tarball, d / Path(tarball).name)
    rep = Path(out) / "bmk_report"
    if (rep / "index.html").exists():
        if (d / "bmk_report").exists():
            shutil.rmtree(d / "bmk_report")
        shutil.copytree(rep, d / "bmk_report")
    (d / "SOURCE.json").write_text(json.dumps({"project": name, "out": str(out), "package": str(root),
                                               "published": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1) + "\n")
    log(f"[export] published -> {d} (evaluate_sim_bmk: BMK={name} bash tools/bmk.sh run \"<deadline>\")")
    return d


def install_local(project_path: str, info: dict, log=print) -> int:
    """install the package into this machine's evaluate_sim_bmk (site bmk_repo), genie_sim and assets root with
    evaluate_sim_bmk's own installer (tools/bmk_package.py)"""
    from .pipeline import Project
    p = Project.load(project_path)
    assets, genie = _roots(p)
    repo = Path(p.external.get("bmk_repo") or "")
    tool = repo / "tools" / "bmk_package.py"
    if not tool.exists():
        log(f"[export] {tool} missing: this evaluate_sim_bmk is older than the package installer; update the submodule")
        return 2
    cmd = ["python3", str(tool), "install", info["dir"], "--repo", str(repo), "--genie-sim", str(genie), "--assets", str(assets)]
    log("[export] " + " ".join(cmd))
    return subprocess.run(cmd).returncode
