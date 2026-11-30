"""bmkgen/sim_version.py (genie_sim / G2 control version: digest, dirty state, export, host verify), its use in the stage
cache keys, and the regression probe comparison of bmkgen/sim_regress.py. Uses a small fake genie_sim git repo."""
import importlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmkgen import pipeline as P
from bmkgen import sim_regress, sim_version as SV

PKG = "source/geniesim_benchmark/src/geniesim_benchmark"


def _w(root: Path, rel: str, txt: str):
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(txt)


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


@pytest.fixture
def fake(tmp_path):
    g, a = tmp_path / "genie_sim", tmp_path / "assets"
    for rel, txt in {
        "VERSION": "3.6.0\n",
        f"{PKG}/app/controllers/api_core.py": "GAIN = 1.0\n",
        f"{PKG}/utils/hard_ik.py": "def ik(): pass\n",
        f"{PKG}/app/robot_cfg/G2_crsB_90d_wbc.json": '{"robot": 1}',
        f"{PKG}/app/robot_cfg/G1_120s.json": '{"other": 1}',
        f"{PKG}/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf": "<robot/>",
        f"{PKG}/app/robot_cfg/G2_crsB_90D/config.yaml": "a: 1\n",
        f"{PKG}/benchmark/config/robot_init_states.py": "TASK_INFO_DICT = {}\n",
        f"{PKG}/benchmark/config/eval_tasks/other.json": "{}",
        f"{PKG}/tests/test_x.py": "x = 1\n",
        "source/geniesim_cli/src/geniesim_cli/cli.py": "def main(): pass\n",
        "source/geniesim/src/geniesim/__init__.py": "",
        "source/geniesim_ros/src/geniesim_ros/__init__.py": "",
        "source/agent2act/src/agent2act/runtime.py": "y = 1\n",
    }.items():
        _w(g, rel, txt)
    _git(g, "init", "-q")
    _git(g, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(g, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    _w(a, "robot/G2_crsB_90d/robot_full_body_collision.usda", "#usda 1.0\n")
    _w(a, "robot/G2_crsB_90d/configuration/robot_base.usd", "base")
    _w(a, "robot/other/x.usd", "other robot")
    raw = {"name": "t", "external": {"genie_sim": str(g)},
           "robot": {"robot_cfg": "G2_crsB_90d_wbc.json", "urdf": f"{g}/{PKG}/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf",
                     "usd": f"{a}/robot/G2_crsB_90d/robot_full_body_collision.usda"},
           "path_map": [[str(a), "/geniesim_assets"], [str(g), "/workspace"]]}
    return SimpleNamespace(g=g, a=a, raw=raw, tmp=tmp_path)


def _id(raw):
    return SV.describe(raw, fresh=True)["id"]


def test_spec_and_files(fake):
    sp = SV.spec(fake.raw)
    assert sp["robot"] == "robot/G2_crsB_90d"
    fs = set(SV.files(str(fake.g), sp["genie"], sp["registry"]))
    assert f"{PKG}/app/controllers/api_core.py" in fs and f"{PKG}/app/robot_cfg/G2_crsB_90D/config.yaml" in fs
    assert f"{PKG}/app/robot_cfg/G2_crsB_90d_wbc.json" in fs and "source/geniesim_cli/src/geniesim_cli/cli.py" in fs
    # not control: other robots' cfg, task registries, tests, other packages
    assert not fs & {f"{PKG}/app/robot_cfg/G1_120s.json", f"{PKG}/benchmark/config/robot_init_states.py",
                     f"{PKG}/benchmark/config/eval_tasks/other.json", f"{PKG}/tests/test_x.py",
                     "source/agent2act/src/agent2act/runtime.py"}
    assert set(SV.files(str(fake.a), sp["assets"])) == {"robot/G2_crsB_90d/robot_full_body_collision.usda",
                                                         "robot/G2_crsB_90d/configuration/robot_base.usd"}


def test_id_changes_only_with_control_files(fake):
    d = SV.describe(fake.raw, fresh=True)
    assert d["genie"]["commit"] and d["genie"]["dirty"] is False and len(d["id"]) == 12
    base = d["id"]
    # other windows' work outside the version: tasks, bmkgen task files, init-state registry, other packages
    _w(fake.g, f"{PKG}/benchmark/config/eval_tasks/bmkgen_x_l0.json", "{}")
    _w(fake.g, f"{PKG}/benchmark/config/llm_task/bmkgen_x/0/scene.usda", "#usda")
    _w(fake.g, f"{PKG}/app/bmkgen_tmp.py", "z = 1\n")
    _w(fake.g, f"{PKG}/benchmark/config/robot_init_states.py", "TASK_INFO_DICT = {}\n# >>> bmkgen t\nX = 1\n# <<< bmkgen t\n")
    _w(fake.g, "source/agent2act/src/agent2act/runtime.py", "y = 2\n")
    _w(fake.g, f"{PKG}/app/robot_cfg/G1_120s.json", '{"other": 2}')
    _w(fake.a, "robot/other/x.usd", "changed")
    d2 = SV.describe(fake.raw, fresh=True)
    assert d2["id"] == base and d2["genie"]["dirty"] is False
    # a control change: id changes, the file is reported dirty
    _w(fake.g, f"{PKG}/app/controllers/api_core.py", "GAIN = 2.0\n")
    d3 = SV.describe(fake.raw, fresh=True)
    assert d3["id"] != base and d3["genie"]["dirty"] and [x["path"] for x in d3["genie"]["dirty_files"]] == [f"{PKG}/app/controllers/api_core.py"]
    _w(fake.g, f"{PKG}/app/controllers/api_core.py", "GAIN = 1.0\n")
    assert _id(fake.raw) == base
    for rel in (f"{PKG}/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf", f"{PKG}/app/robot_cfg/G2_crsB_90d_wbc.json"):
        old = (fake.g / rel).read_text()
        _w(fake.g, rel, old + " ")
        assert _id(fake.raw) != base, rel
        _w(fake.g, rel, old)
    _w(fake.a, "robot/G2_crsB_90d/configuration/robot_base.usd", "base2")      # robot USD in genie_sim_assets
    assert _id(fake.raw) != base
    _w(fake.a, "robot/G2_crsB_90d/configuration/robot_base.usd", "base")
    _w(fake.g, f"{PKG}/utils/new_controller.py", "N = 1\n")                     # untracked control file: dirty
    d4 = SV.describe(fake.raw, fresh=True)
    assert d4["id"] != base and d4["genie"]["dirty_files"][0]["status"] == "??"
    assert SV.describe({"external": {"genie_sim": "/nonexistent"}, "robot": {}}, fresh=True)["id"] != base


def test_export_and_verify(fake, tmp_path):
    base = _id(fake.raw)
    _w(fake.g, f"{PKG}/benchmark/config/robot_init_states.py", "TASK_INFO_DICT = {}\nOTHER_WINDOW = 1\n")   # registry: ignored
    m = SV.export(fake.raw, base=tmp_path / "exp", log=lambda *_: None)
    d = Path(m["dir"])
    assert m["id"] == base and d.name == base and (d / SV.META).is_file()
    assert (d / "VERSION").is_file() and (d / "source/geniesim_ros/src/geniesim_ros/__init__.py").is_file()
    assert not (d / "source/agent2act").exists()                                # only the editable genie packages
    assert "OTHER_WINDOW" not in (d / PKG / "benchmark/config/robot_init_states.py").read_text()   # committed content
    assert (d / SV.ASSETS_SUB / "robot/G2_crsB_90d/configuration/robot_base.usd").read_text() == "base"
    assert (d / SV.TOOLS_SUB / "sim_version.py").is_file()
    assert SV.export(fake.raw, base=tmp_path / "exp", log=lambda *_: None)["dir"] == str(d)          # reused
    # host side: the stand-alone script on the dir (as sim_host_run.sh --genie-sync / the workers run it)
    py = ["python3", str(d / SV.TOOLS_SUB / "sim_version.py"), "verify", str(d), "--expect", base]
    r = subprocess.run(py, capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout)["ok"]
    _w(d, f"{PKG}/benchmark/config/eval_tasks/bmkgen_t_l0.json", "{}")          # task files synced in later: still ok
    _w(d, f"{PKG}/benchmark/config/robot_init_states.py", "TASK_INFO_DICT = {}\n# >>> bmkgen t\n# <<< bmkgen t\n")
    _w(d, "output/evaluate_sim_bmk/bmk/x.py", "m = 1\n")
    assert subprocess.run(py, capture_output=True).returncode == 0
    live = subprocess.run(py + ["--live-assets", str(fake.a), "--require-live"], capture_output=True, text=True)
    assert live.returncode == 0 and json.loads(live.stdout)["live_assets"]["ok"]
    _w(fake.a, "robot/G2_crsB_90d/configuration/robot_base.usd", "drifted")    # 4-GPU devbox: shared robot dir differs
    assert subprocess.run(py + ["--live-assets", str(fake.a), "--require-live"], capture_output=True).returncode == 4
    _w(d, f"{PKG}/app/controllers/api_core.py", "GAIN = 3.0\n")                # someone edited the version dir
    r = subprocess.run(py, capture_output=True, text=True)
    assert r.returncode == 3 and not json.loads(r.stdout)["ok"]
    # inside the version dir (container view), describe reports the exported commit and the same content id
    _w(d, f"{PKG}/app/controllers/api_core.py", "GAIN = 1.0\n")
    raw2 = dict(fake.raw, external={"genie_sim": str(d)}, path_map=[[str(d / SV.ASSETS_SUB), "/geniesim_assets"]])
    raw2["robot"] = dict(fake.raw["robot"], urdf=f"{d}/{PKG}/app/robot_cfg/G2_crsB_90D/G2_crsB_90D.urdf",
                         usd=f"{d / SV.ASSETS_SUB}/robot/G2_crsB_90d/robot_full_body_collision.usda")
    dv = SV.describe(raw2, fresh=True)
    assert dv["id"] == base and dv["genie"]["exported"] and dv["genie"]["commit"] == m["genie"]["commit"]


def test_export_refuses_dirty_unless_allowed(fake, tmp_path):
    _w(fake.g, f"{PKG}/app/controllers/api_core.py", "GAIN = 2.0\n")
    with pytest.raises(SV.DirtyGenie, match="api_core.py"):
        SV.export(fake.raw, base=tmp_path / "exp", log=lambda *_: None)
    dirty_id = _id(fake.raw)
    m = SV.export(fake.raw, allow_dirty=True, base=tmp_path / "exp", log=lambda *_: None)
    assert m["id"] == dirty_id and m["genie"]["dirty"] and m["genie"]["dirty_hash"] and m["allow_dirty"]
    assert (Path(m["dir"]) / PKG / "app/controllers/api_core.py").read_text() == "GAIN = 2.0\n"
    os.remove(fake.g / PKG / "utils/hard_ik.py")                                 # a deleted control file
    m2 = SV.export(fake.raw, allow_dirty=True, base=tmp_path / "exp", log=lambda *_: None)
    assert not (Path(m2["dir"]) / PKG / "utils/hard_ik.py").exists() and m2["id"] != m["id"]


def _ctx(raw, state=None):
    return SimpleNamespace(p=SimpleNamespace(raw=raw), state=state or {}, llm=SimpleNamespace(backend="off"),
                           local=lambda x: x)


def test_stage_hash_includes_sim_version(fake, monkeypatch):
    ctx = _ctx(fake.raw)
    mods = {n: importlib.import_module(f"bmkgen.stages.{n}") for n in P.STAGES}
    sim_stages = {n for n, m in mods.items() if getattr(m, "SIM_VERSION", False)}
    assert sim_stages == {"s5_layout", "s6_build", "s7_physics", "s8_oracle", "s9_judge"}
    h0 = {n: P._hash_inputs(ctx, mods[n], n) for n in ("s4_tasks", *sorted(sim_stages))}
    monkeypatch.setattr(SV, "stage_id", lambda c: "0123456789ab")              # a control update
    h1 = {n: P._hash_inputs(ctx, mods[n], n) for n in h0}
    assert h1["s4_tasks"] == h0["s4_tasks"]
    assert all(h1[n] != h0[n] for n in sim_stages)
    monkeypatch.setenv("BMKGEN_REUSE", "1")                                      # per-layout reuse keys too
    k = P.reuse_key(ctx, "s8_oracle")
    monkeypatch.setattr(SV, "stage_id", lambda c: "ba9876543210")
    assert P.reuse_key(ctx, "s8_oracle") != k


def test_genie_path(monkeypatch):
    monkeypatch.delenv("BMKGEN_GENIE_ROOT", raising=False)
    assert P.genie_path("/workspace/output/m") == "/workspace/output/m"
    monkeypatch.setenv("BMKGEN_GENIE_ROOT", "/sim/genie_sim_versions/abc")
    assert P.genie_path("/workspace/output/m") == "/sim/genie_sim_versions/abc/output/m"
    assert P.genie_path("/workspace") == "/sim/genie_sim_versions/abc"
    assert P.genie_path("/workspacex/a") == "/workspacex/a" and P.genie_path("/geniesim_assets/a") == "/geniesim_assets/a"


def _summ(out, t, lay, ok, sim="new", end="success"):
    f = out / "artifacts" / "s8_oracle" / t / f"{lay}_summary.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"ok": ok, "sim_version": {"id": sim}, "runs": [{"end_reason": end}]}))


def test_regress_probe_and_compare(tmp_path):
    out = tmp_path / "out"
    (out / "artifacts" / "s5_layout").mkdir(parents=True)
    man = [{"task_id": t, "layout": f"L{i}"} for t in ("a", "b", "c", "d") for i in range(3)]
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    (out / "artifacts" / "s5_layout" / "kept_tasks.json").write_text(json.dumps({"kept": ["a", "b", "c", "d"]}))
    _summ(out, "a", "L0", False, "old")
    _summ(out, "a", "L2", True, "old")          # a: the previously successful layout probes
    _summ(out, "b", "L1", False, "old")         # b: only a failed previous result
    _summ(out, "c", "L0", True, "old")
    picks = sim_regress.probe_layouts(out)
    assert picks == [["a", "L2"], ["b", "L1"], ["c", "L0"], ["d", "L0"]]
    prev = tmp_path / "prev"
    assert sim_regress.snapshot_prev(out, picks, prev) == 3
    import time
    t0 = time.time()
    _summ(out, "a", "L2", False, "new")         # regression
    _summ(out, "b", "L1", True, "new")          # fixed
    _summ(out, "c", "L0", False, "new", end="no_result")   # infrastructure: not comparable
    c = sim_regress.compare(prev, out, picks, "new", t_start=t0, max_drop=0.2)
    assert c["comparable"] == 2 and c["prev_rate"] == 0.5 and c["new_rate"] == 0.5 and not c["stop"]
    assert c["newly_failed"] == ["a/L2"] and c["newly_ok"] == ["b/L1"]
    _summ(out, "b", "L1", False, "new")
    c = sim_regress.compare(prev, out, picks, "new", t_start=t0, max_drop=0.2)
    assert c["new_rate"] == 0.0 and c["drop"] == 0.5 and c["stop"] and "STOP" in sim_regress.text(c)
    s7 = out / "artifacts" / "s7_physics" / "d" / "L0.json"       # d: no previous result, s7 failed now
    s7.parent.mkdir(parents=True)
    s7.write_text(json.dumps({"ok": False}))
    row = {r["task"]: r for r in sim_regress.compare(prev, out, picks, "new", t_start=t0)["rows"]}
    assert row["d"]["new"] == "s7_fail" and not row["d"]["comparable"]


def test_accept_previous_version_skips_failed(tmp_path):
    import yaml
    from bmkgen import accept
    out = tmp_path / "out"
    f = tmp_path / "p.yaml"
    f.write_text(yaml.safe_dump({"name": "t", "out": str(out), "scene": {}, "assets": [], "robot": {"id": "r"},
                                 "llm": {"enabled": False, "backend": "off"}}))
    for name, s in (("20261101_000000", {"sim_version": {"accept": {"id": "aaa"}, "batch": {"id": "aaa"}}}),
                    ("20261102_000000", {"failed": True, "sim_version": {"accept": {"id": "bbb"}}})):
        (out / "accept" / name).mkdir(parents=True)
        (out / "accept" / name / "summary.json").write_text(json.dumps(s))
    a = SimpleNamespace(project=str(f), resume=False)
    acc = accept.Accept(a)
    assert acc.previous_version() == {"id": "aaa", "accept": "20261101_000000"}   # the regressed run does not count


def test_batch_env_carries_the_version(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("sim_batch", Path(__file__).resolve().parents[2] / "tools" / "sim_batch.py")
    PB = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PB)
    monkeypatch.setenv("BMKGEN_GENIE_VERSION", "stale")
    out = tmp_path / "out"
    out.mkdir()
    a = SimpleNamespace(project="p", stages=["s8"], tasks=None, gpus="6", slots=1, parallel=1, stagger=0,
                        batch_dir=str(tmp_path / "b"), consolidate=False, no_tmax=True, genie_version="shared")
    b = PB.Batch(a, {"name": "t", "out": str(out)})
    b.genie_version()
    assert "BMKGEN_GENIE_VERSION" not in b.base_env() and json.loads((tmp_path / "b" / "sim_version.json").read_text())["mode"] == "shared"
    b.simv = {"id": "da47934f31d7"}
    assert b.base_env()["BMKGEN_GENIE_VERSION"] == "da47934f31d7"
