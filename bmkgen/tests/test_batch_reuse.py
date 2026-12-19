"""traj_reuse (record / rank, host side), batch code snapshot from git HEAD, accept stops after a failed sim step,
multi-host batch arguments"""
import importlib.util
import json
import math
import subprocess
import types
from pathlib import Path

import pytest

from bmkgen import primitives as PR
from bmkgen import traj_reuse as TR

REPO = Path(__file__).resolve().parents[2]


def _batch_mod():
    spec = importlib.util.spec_from_file_location("sim_batch_t", REPO / "tools" / "sim_batch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _plan(obj_xy=(1.0, 0.2), obj_yaw=30.0, stance=(0.4, 0.2, 0.0)):
    grasp = {"op": "grasp", "obj": "Cola", "asset_id": "cola", "xyz": [obj_xy[0], obj_xy[1], 0.9], "yaw": obj_yaw,
             "size": [0.06, 0.06, 0.2], "bottom_offset": 0.0, "center_z": 1.0, "round": True,
             "grasps": [{"pos": [0, 0, 0.1], "approach": [1, 0, 0], "closing": [0, 1, 0], "kind": "side"}]}
    return {"task_id": "t", "layout": "L0", "template": "pick_place", "arm": "right", "start": [0, 0, 0],
            "init_state": {}, "ik_cfg": "",
            "steps": [{"op": "navigate", "site": "src", "path": [list(stance)]}, grasp,
                      {"op": "lift", "dz": 0.1, "carry": [-0.2, 0.0, 0.25]},
                      {"op": "navigate", "site": "dst", "path": [[2.0, 0.0, 90.0]]},
                      {"op": "place", "obj": "cola", "target": [2.0, 0.6, 0.8], "bottom_offset": 0.0, "release_dz": 0.005,
                       "drop": 0.15, "above": 0.06},
                      {"op": "release", "retreat": 0.1}]}


def test_blocks_and_record():
    plan = _plan()
    bl = TR._blocks(plan)
    assert [(b, i, j) for b, i, j, _ in bl] == [(0, 1, 5)]
    assert bl[0][3] == [0.4, 0.2, 0.0]
    stance = bl[0][3]
    cands = PR._grasp_candidates(plan["steps"][1], stance)
    g, Rc, pre = cands[1]
    q = [0.0] * 14
    carry = PR.carry_point(("rel", (-0.10, 0.0, 0.20)), g)
    steps = [{"kind": "jt", "name": "descend", "traj": [q, q], "fix": {"g": list(g), "pre": list(pre), "R": Rc.as_quat().tolist(),
                                                                      "o_nom": [0, 0, 0], "obj": "Cola"}}]
    log = [json.dumps({"event": "planner", "msg": f"[primitives] carry {[round(float(x), 6) for x in carry]}: scene clearance 0.05 m"})]
    e = TR.record(plan, steps, log, "L0", "t")
    b = e["blocks"][0]
    assert b["supported"] and b["cand"] == 1 and b["n_cands"] == len(cands)
    assert b["carry"] == ["rel", [-0.10, 0.0, 0.20]]
    assert b["cand_err"][0] < 1e-6 and b["cand_err"][1] < 1e-3
    # ranking on another layout of the task: closest object pose in the stance frame first
    e2 = json.loads(json.dumps(e))
    e2["layout"] = "L1"
    e2["blocks"][0]["obj_base"] = [5.0, 5.0, 0.0]
    r = TR._ranked([e2, e], 0, plan["steps"][1], stance)
    assert [x[1] for x in r] == ["L0", "L1"]
    # a stored block of another object is not offered
    e3 = json.loads(json.dumps(e))
    e3["blocks"][0]["obj"] = "Orange"
    assert TR._ranked([e3], 0, plan["steps"][1], stance) == []


def test_obj_frame_follows_object_yaw():
    for rnd in (True, False):           # round objects too: their candidates turn with the object yaw
        s = {"xyz": [1.0, 0.0, 0.9], "yaw": 40.0, "round": rnd}
        assert math.isclose(math.degrees(TR.obj_frame(s, [0, 0, 10.0])[1]), 30.0)


def test_lib_files_and_reuse_self(tmp_path):
    ctx = types.SimpleNamespace(art=tmp_path)
    d = tmp_path / "s8_oracle" / "t"
    d.mkdir(parents=True)
    for lay in ("L0", "L1"):
        (d / f"{lay}_traj.json").write_text(json.dumps({"version": TR.VERSION, "task_id": "t", "layout": lay, "blocks": []}))
    (d / "L2_traj.json").write_text(json.dumps({"version": 0, "layout": "L2"}))       # old format: ignored
    e = {"task_id": "t", "layout": "L1"}
    f = TR.write_lib(ctx, e, tmp_path / "lib.json", {})
    assert [x["layout"] for x in json.loads(f.read_text())] == ["L1", "L0"]          # own layout first
    f = TR.write_lib(ctx, e, tmp_path / "lib.json", {"reuse_self": False})
    assert [x["layout"] for x in json.loads(f.read_text())] == ["L0"]
    assert TR.write_lib(ctx, e, tmp_path / "lib.json", {"reuse_trajectories": False}) is None


def test_snapshot_from_git_head(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    g = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)
    g("init", "-q")
    (repo / "a.py").write_text("x = 1\n")
    g("add", "a.py")
    g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "a")
    (repo / "a.py").write_text("x = 2  # uncommitted, another window\n")
    (repo / "untracked.py").write_text("y = 1\n")
    pd = tmp_path / "patches"
    pd.mkdir()
    (pd / "01_b.patch").write_text("diff --git a/b.py b/b.py\nnew file mode 100644\n--- /dev/null\n+++ b/b.py\n@@ -0,0 +1 @@\n+z = 3\n")
    info = _batch_mod().make_snapshot(repo, tmp_path / "code", pd)
    code = tmp_path / "code"
    assert (code / "a.py").read_text() == "x = 1\n"
    assert not (code / "untracked.py").exists()
    assert (code / "b.py").read_text() == "z = 3\n"
    assert info["dirty"] and info["commit"] and [p["name"] for p in info["patches"]] == ["01_b.patch"]
    assert json.loads((code / "SNAPSHOT.json").read_text())["commit"] == info["commit"]
    (pd / "02_bad.patch").write_text("diff --git a/nope.py b/nope.py\n--- a/nope.py\n+++ b/nope.py\n@@ -1 +1 @@\n-a\n+b\n")
    with pytest.raises(RuntimeError):
        _batch_mod().make_snapshot(repo, tmp_path / "code2", pd)


def test_accept_freeze_skipped_after_failed_sim(tmp_path):
    from bmkgen import accept
    A = object.__new__(accept.Accept)
    A.status = {"steps": {"sim": {"rc": 1, "done": True}}}
    A.status_f = tmp_path / "status.json"
    A.log = lambda m: None
    A.project = "p.yaml"
    ran = []
    A.sh = lambda cmd, **kw: ran.append(cmd) or 0
    assert A.freeze() == 99 and not ran
    assert "sim step exit 1" in A.status["failed"]
    A.status = {"steps": {"sim": {"rc": 0, "done": True}}}
    assert A.freeze() == 0 and ran


def test_multi_host_args(monkeypatch, tmp_path):
    m = _batch_mod()
    seen = {}

    class B:
        def __init__(self, a, p):
            seen["a"] = a

        def run(self):
            return 0
    monkeypatch.setattr(m, "Batch", B)
    monkeypatch.setattr(m, "load_project", lambda p: {"out": str(tmp_path)})
    assert m.main(["run", "x.yaml", "--host", "gpu8,gpu4", "--slots", "3", "--host-gpus", "gpu4=0 1",
                   "--host-slots", "gpu4=4"]) == 0
    a = seen["a"]
    assert a.host_gpus_map == {"gpu8": "0 2 3 6 7", "gpu4": "0 1"} and a.host_slots_map == {"gpu4": 4}
    assert a.parallel == 5 * 3 + 2 * 4
    with pytest.raises(SystemExit):
        m.main(["run", "x.yaml", "--host", "cloud8,devbox4", "--host-gpus", "cloud8=0 1"])     # old host names (aliases); GPU 1 of the 8-GPU host is not ours
    with pytest.raises(SystemExit):
        m.main(["run", "x.yaml", "--host", "cloud8,devbox4", "--mode", "container"])


def test_cand_order_round_in_base_frame():
    from scipy.spatial.transform import Rotation as Rot
    plan = _plan()
    g0 = dict(plan["steps"][1], grasps=[{"pos": [0, 0, 0], "approach": [0, 0, -1], "closing": [0, 1, 0], "kind": "top"}])
    stance = [0.4, 0.2, 0.0]
    cands = PR._grasp_candidates(g0, stance)
    # stored on another layout: the wrist 10 deg away (base frame) from candidate 2; the object yaw differs by 30 deg
    x = {"R_base": (Rot.from_euler("z", 10, degrees=True) * cands[2][1]).as_quat().tolist(),
         "R_obj": [0, 0, 0, 1]}
    _, yaw = TR.obj_frame(g0, stance)
    assert TR._cand_order(cands, g0, yaw, x)[0] == 2
    g1 = dict(g0, round=False)                       # not round: object frame, R_obj identity matches nothing here
    assert TR._cand_order(cands, g1, yaw, x) == [] or TR._cand_order(cands, g1, yaw, x)[0] != 2
