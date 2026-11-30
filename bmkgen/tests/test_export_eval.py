"""generative-sim-bmk -> evaluate_sim_bmk evaluation package (bmkgen/export_eval.py) + evaluate_sim_bmk's installer"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bmkgen import export_eval

REPO = Path(__file__).resolve().parents[2]
TID = "pick_place__cup__a__b"
REG = "source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/robot_init_states.py"
BLOCK_T = '# >>> bmkgen t (generated)\nBMKGEN_T_STATES = {"init_arm": [0.1]}\nTASK_INFO_DICT.update({"bmkgen_t_x": {"g2": BMKGEN_T_STATES}})\n# <<< bmkgen t'
BLOCK_T2 = "# >>> bmkgen t2\nTASK_INFO_DICT.update({})\n# <<< bmkgen t2"


def _fake_project(tmp: Path) -> Path:
    """an out dir as s4-s9 leave it: 2 layouts (reference solution ok on L0, failed on L1), genie task files, the
    USD chain physics -> annotate -> ingest -> base asset outside the out dir"""
    assets, genie = tmp / "assets", tmp / "genie"
    out = assets / "bmkgen_out" / "t"
    art = out / "artifacts"
    for d, txt in {art / "s0_ingest/cup/asset.usda": "#usda 1.0\n( subLayers = [@../../../../../objects/cup.usda@] )\n",
                   art / "s1_annotate/cup/asset.usda": "#usda 1.0\n( subLayers = [@../../s0_ingest/cup/asset.usda@] )\n",
                   art / "s1b_physics/cup/physics.usda": "#usda 1.0\n( subLayers = [@../../s1_annotate/cup/asset.usda@] )\n",
                   assets / "objects/cup.usda": "#usda 1.0\n",
                   out / "contract.yaml": "version: bmkgen-0.1\n",
                   art / f"s4_tasks/cards/{TID}.yaml": "id: K10\nt_max: 240.0\n"}.items():
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(txt)
    man = []
    for i in range(2):
        task = f"bmkgen_t_{TID}_l{i}"
        scene = out / "scenes" / f"{task}.usda"
        scene.parent.mkdir(parents=True, exist_ok=True)
        scene.write_text("#usda 1.0\ndef Xform \"bg\" ( references = @/geniesim_assets/background/room.usda@ ) {}\n")
        g = genie / "source/geniesim_benchmark/src/geniesim_benchmark"
        files = {g / f"config/{task}.yaml": f"benchmark:\n  task_name: {task}\n",
                 g / f"benchmark/config/eval_tasks/{task}.json": json.dumps({"scene": {"scene_usd": f"bmkgen_out/t/scenes/{task}.usda"}}),
                 g / f"benchmark/config/llm_task/{task}/0/scene.usda":
                     "#usda 1.0\ndef Xform \"Cup\" ( references = @/geniesim_assets/bmkgen_out/t/artifacts/s1b_physics/cup/physics.usda@ ) {}\n"}
        for f, txt in files.items():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(txt)
        man.append({"task": task, "task_id": TID, "layout": f"L{i}", "template": "pick_place", "card_id": "K10",
                    "spec": str(art / f"s4_tasks/cards/{TID}.yaml"), "contract": str(out / "contract.yaml"),
                    "platform": "g2_crsb_90d", "bindings": {"obj": "Cup"}, "robot": [0, 0, 0], "arm": "right",
                    "route": {"src": []}, "plan": "/x/plan.json", "instruction": "move the cup", "t_max_steps": 7200,
                    "control_hz": 30.0, "scene_usd": f"bmkgen_out/t/scenes/{task}.usda",
                    "objects": [{"name": "Cup", "asset_id": "cup", "usd": "/geniesim_assets/bmkgen_out/t/artifacts/s1b_physics/cup/physics.usda"}],
                    "files": [str(f) for f in files]})
    (out / "manifest_g2m.json").write_text(json.dumps(man))
    (genie / REG).parent.mkdir(parents=True, exist_ok=True)
    (genie / REG).write_text(f"TASK_INFO_DICT = {{}}\n\n{BLOCK_T}\n\n{BLOCK_T2}\n")
    (art / "s9_judge/tasks").mkdir(parents=True)
    (art / "s9_judge/tasks" / f"{TID}.json").write_text(json.dumps({"oracle": {"L0": {"ok": True, "duration_s": 90.0},
                                                                               "L1": {"ok": False, "duration_s": 230.0}}}))
    (art / "s9_judge/t_max.json").write_text(json.dumps({TID: {"validated": True, "t_max_s": 230.0}}))
    p = tmp / "p.yaml"
    p.write_text(yaml.safe_dump({"name": "t", "out": str(out), "scene": {"usd": str(assets / "background/room.usda")},
                                 "robot": {}, "assets": [], "llm": {"enabled": False},
                                 "path_map": [[str(assets), "/geniesim_assets"], [str(genie), "/workspace"]],
                                 "external": {"genie_sim": str(genie), "bmk_repo": str(tmp / "nope"), "bmk_mirror": str(tmp / "nope")}}))
    return p


def test_export_package(tmp_path):
    p = _fake_project(tmp_path)
    logs = []
    info = export_eval.build(str(p), log=logs.append)
    root = Path(info["dir"])
    man = json.loads((root / "repo" / info["manifest"]).read_text())
    assert [e["layout"] for e in man] == ["L0"] and info["ref_success"] == "1/1" and info["ref_success_all_layouts"] == "1/2"
    e = man[0]
    assert e["spec"] == f"configs/bmkgen/t/cards/{TID}.yaml" and e["contract"] == "configs/bmkgen/t/contract.yaml"
    assert e["source"] == "generative-sim-bmk" and e["ref"]["ok"] and e["gripper_force"] == 4 and e["stepout_scale"] == 1
    assert "route" not in e and "plan" not in e and "files" not in e          # the reference solution's ground truth stays out
    a = root / "genie_sim_assets/bmkgen_out/t"
    assert sorted(str(f.relative_to(a)) for f in a.rglob("*") if f.is_file()) == [
        "artifacts/s0_ingest/cup/asset.usda", "artifacts/s1_annotate/cup/asset.usda", "artifacts/s1b_physics/cup/physics.usda",
        "scenes/bmkgen_t_pick_place__cup__a__b_l0.usda"]
    assert info["requires"] == ["background/room.usda", "objects/cup.usda"]
    assert (root / "genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/config/bmkgen_t_pick_place__cup__a__b_l0.yaml").is_file()
    assert not list(root.rglob("*_l1*"))
    assert info["t_max_not_applied"] == [TID] and any("tmax" in x for x in logs)
    sums = (root / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == sum(1 for f in root.rglob("*") if f.is_file()) - 1
    assert Path(info["tarball"]).is_file()
    assert (root / "genie_sim_registry/robot_init_states.block.py").read_text() == BLOCK_T + "\n"   # only this project's block
    assert info["genie_registry"][0]["file"] == REG and info["genie_registry"][0]["begin"] == "# >>> bmkgen t"
    info2 = export_eval.build(str(p), select="all", tar=False, log=logs.append)
    assert info2["layouts"] == 2 and "tarball" not in info2


def _installer():
    t = REPO / "evaluate_sim_bmk" / "tools" / "bmk_package.py"       # the submodule this checkout pins
    if t.is_file():
        return t
    pytest.skip("evaluate_sim_bmk without tools/bmk_package.py")


def test_package_installs_with_evaluate_sim_bmk(tmp_path):
    tool = _installer()
    info = export_eval.build(str(_fake_project(tmp_path / "src")), log=lambda *_: None)
    dst = tmp_path / "dst"
    (dst / "genie" / REG).parent.mkdir(parents=True)
    (dst / "genie" / REG).write_text(f"TASK_INFO_DICT = {{1: 2}}\n# >>> bmkgen t\nOLD = 1\n# <<< bmkgen t\n{BLOCK_T2}\n")   # stale block
    args = [sys.executable, str(tool), "install", info["tarball"], "--repo", str(dst / "repo"),
            "--genie-sim", str(dst / "genie"), "--assets", str(dst / "assets")]
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 3 and "objects/cup.usda" in r.stderr          # base assets the scenes reference: missing there
    for rel in info["requires"]:
        (dst / "assets" / rel).parent.mkdir(parents=True, exist_ok=True)
        (dst / "assets" / rel).write_text("#usda 1.0\n")
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    reg = (dst / "genie" / REG).read_text()                 # spliced like s6: stale block replaced, the rest untouched
    assert "OLD = 1" not in reg and reg.count("# >>> bmkgen t ") == 1 and BLOCK_T2 in reg and reg.startswith("TASK_INFO_DICT = {1: 2}")
    assert (dst / "repo" / info["manifest"]).is_file() and (dst / "assets/bmkgen_out/t/artifacts/s1b_physics/cup/physics.usda").is_file()
    g = subprocess.run([sys.executable, str(tool), "is-generated", info["manifest"], "--code", str(dst / "repo")])
    assert g.returncode == 0
    # a finished run: the online judge result of the installed task, summarised like tools/bmk.sh report does
    task = json.loads((dst / "repo" / info["manifest"]).read_text())[0]["task"]
    hook = dst / "out" / "run1" / task / "hook" / "x"
    hook.mkdir(parents=True)
    (hook / "result.json").write_text(json.dumps({"valid": True, "result": {"success": False, "end_reason": "timeout",
                                                                             "failure_tags": ["never_grasped"]}}))
    s = subprocess.run([sys.executable, str(tool), "summary", str(dst / "out" / "run1"), "--manifest", info["manifest"],
                        "--code", str(dst / "repo"), "--out", str(dst / "rep")], capture_output=True, text=True)
    assert s.returncode == 0, s.stderr
    sm = json.loads((dst / "rep" / "summary.json").read_text())
    assert sm["total"]["valid"] == 1 and sm["total"]["success"] == 0 and sm["tasks"][TID]["end_reasons"] == {"timeout": 1}
