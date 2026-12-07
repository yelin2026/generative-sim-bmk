"""bmkgen/bmk_report.py: BMK rows from the evaluation packages, videos of successful reference episodes, html"""
import io
import json
import tarfile
from pathlib import Path

import yaml

from bmkgen import bmk_report as R


def _add(t, name, data: bytes):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    t.addfile(ti, io.BytesIO(data))


def _pkg(out: Path, name="p__t1"):
    man = [{"task": f"bmkgen_p_t1_l{i}", "task_id": "t1", "layout": f"L{i}", "instruction": "Open it.", "split": "base",
            "t_max_steps": 2400, "control_hz": 30.0, "ref": {"ok": True, "duration_s": 30.0 + i}} for i in (0, 2)]
    card = {"id": "K1", "name_zh": "FRC-3 拧开果酱罐盖", "capabilities": ["PHY", "DEX"], "t_max": 80.0,
            "instructions": ["把盖子拧开"], "steps": [{"id": "turned", "expr": {"joint_ge": {"deg": 20}}}],
            "goal": {"step_ok": {"id": "turned"}}, "failure_tags": {"never_turned": {"desc": "没拧动"}}, "violations": ["fallen"]}
    info = {"project": name, "ref_success": "2/2", "ref_success_all_layouts": "2/3", "generator": {"commit": "abc"}}
    tp = out / "eval_package" / f"eval_package_{name}.tar.gz"
    tp.parent.mkdir(parents=True)
    with tarfile.open(tp, "w:gz") as t:
        _add(t, f"eval_package_{name}/BMK_PACKAGE.json", json.dumps(info).encode())
        _add(t, f"eval_package_{name}/repo/configs/bmkgen/{name}/manifest.json", json.dumps(man).encode())
        _add(t, f"eval_package_{name}/repo/configs/bmkgen/{name}/cards/t1.yaml", yaml.safe_dump(card, allow_unicode=True).encode())
    sup = out / "eval_package" / "superseded_old"
    sup.mkdir()
    (sup / "eval_package_old.tar.gz").write_bytes(b"x")
    return tp


def test_rows_videos_html(tmp_path, monkeypatch):
    out = tmp_path / "out"
    _pkg(out)
    assert [p.name for p in R.packages(out)] == ["eval_package_p__t1.tar.gz"]          # superseded skipped
    ok = out / "runs" / "bmkgen_p_t1_l0" / "r1"
    ok.mkdir(parents=True)
    (ok / "bmkgen_video.mp4").write_bytes(b"mp4")
    (ok / "bmkgen_video.json").write_text(json.dumps({"success": True, "ok": True}))
    nul = out / "runs" / "bmkgen_p_t1_l0" / "r2_null_flail"
    nul.mkdir(parents=True)
    (nul / "bmkgen_video.mp4").write_bytes(b"null")
    bad = out / "runs" / "bmkgen_p_t1_l2" / "r1"
    bad.mkdir(parents=True)
    (bad / "bmkgen_video.mp4").write_bytes(b"fail")
    (bad / "bmkgen_video.json").write_text(json.dumps({"success": False}))
    (out / "artifacts" / "s9_judge").mkdir(parents=True)
    (out / "artifacts" / "s9_judge" / "report.json").write_text(json.dumps(
        {"t1": {"null_policies": {"stand_still": {"ok": True}, "flail": {"ok": False}}}}))

    class P:
        name = "p"
    class C:
        def __init__(self, *a, **k):
            self.out, self.p = out, P
    import bmkgen.pipeline as PL
    monkeypatch.setattr(PL, "Ctx", C)
    monkeypatch.setattr(PL.Project, "load", staticmethod(lambda p: None))
    rows = R.collect([str(tmp_path / "p.yaml")])
    assert len(rows) == 1
    r = rows[0]
    assert (r["code"], r["cat"], r["name"]) == ("FRC-3", "力反馈", "拧开果酱罐盖")
    assert [L["layout"] for L in r["layouts"]] == ["L0", "L2"]
    assert r["layouts"][0]["video"].endswith("r1/bmkgen_video.mp4") and r["layouts"][1]["video"] is None
    assert r["nulls"] == {"stand_still": True, "flail": False}
    assert r["layouts"][0]["t_max_s"] == 80.0
    p = R.render(rows, tmp_path / "rep", "T")
    h = p.read_text()
    assert "把盖子拧开" in h and "未渲染视频" in h and "videos/p__t1/L0.mp4" in h and "install-bmk" in h
    assert (tmp_path / "rep" / "videos" / "p__t1" / "L0.mp4").read_bytes() == b"mp4"


def test_accept_report_step():
    from bmkgen import accept as AC
    assert AC.STEPS[-1] == "report"


def test_violation_entries_with_params():
    from bmkgen.bmk_report import _violation
    assert _violation("knock_over") == "knock_over"
    assert _violation({"push": {"push_cm": 2.0}}) == "push(push_cm=2.0)"
    assert _violation({"fallen": None}) == "fallen"


def test_report_name_from_project():
    from bmkgen.bmk_report import report_name, code_of
    assert report_name({"report": {"name_zh": "ART-1 开冰箱"}}, "x") == "ART-1 开冰箱"
    assert report_name({"report": {"name_zh": {"a": "DFM-2 毛巾折叠"}}}, "a") == "DFM-2 毛巾折叠"
    assert report_name({}, "a") is None
    assert code_of("ART-1 开冰箱") == "ART-1"
