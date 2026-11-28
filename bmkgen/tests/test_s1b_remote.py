"""s1b on another host (bmkgen/s1b_remote.py): job path mapping, incomplete chunks, mirror digest. No ssh: the
transport functions are replaced."""
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmkgen import s1b_remote as R
from bmkgen import sitecfg


def _ctx(tmp_path, out_name="proj"):
    out = Path(R.ASSETS_HOST) / "bmkgen_out" / out_name
    art = tmp_path / "art"
    (art / "s1_annotate" / "cola").mkdir(parents=True)
    (art / "s1_annotate" / "cola" / "asset.usda").write_text("#usda 1.0\n")
    p = SimpleNamespace(raw={"physics": {"host": "mm-dev4"}}, assets=[{"id": "cola", "path": str(tmp_path / "cola_src")}])
    return SimpleNamespace(out=out, art=art, p=p)


def _jobs():
    ctr = "/geniesim_assets/bmkgen_out/proj"
    return [{"rig": {"usd": "/geniesim_assets/robot/r.usda"}, "result": f"{ctr}/artifacts/s1b_physics/_results_0.json",
             "assets": [{"asset_id": "cola", "usd": f"{ctr}/artifacts/s1_annotate/cola/asset.usda"}]}]


def test_run_maps_paths_and_checks_completeness(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    sent, cmds = {}, []

    def ssh(host, cmd, data=None, timeout=0, log=None):
        cmds.append(cmd)
        if data is not None:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                for m in tf.getmembers():
                    sent[m.name] = tf.extractfile(m).read()
        return ""
    results = {"assets": {"cola": {"usd": "X/artifacts/s1_annotate/cola/asset.usda"}}}

    def fetch(host, path, raw=False):
        if path.endswith("_results_0.json"):
            rd = cmds[0].split("mkdir -p ")[1].split(" ")[0]
            ctr = "/geniesim_assets/bmkgen_out/" + Path(rd).name
            return json.dumps(results).replace("X", ctr).encode()
        raise RuntimeError("no file")
    monkeypatch.setattr(R, "_ssh", ssh)
    monkeypatch.setattr(R, "_fetch", fetch)
    monkeypatch.setattr(R, "_cleanup", lambda h, d: cmds.append(f"cleanup {d}"))
    res = R.run(ctx, _jobs(), {"host": "mm-dev4"}, log=lambda *_: None)
    rd = cmds[0].split("mkdir -p ")[1].split(" ")[0]
    # job dir: a sibling of the out dir at the same depth on the mirror (relative asset references keep working)
    assert rd.startswith(f"{sitecfg.host('mm-dev4')['sim_root']}/genie_sim_assets/bmkgen_out/proj__s1b_")   # site sim_root
    job = json.loads(sent["artifacts/s1b_physics/_job_0.json"])
    assert job["assets"][0]["usd"].startswith("/geniesim_assets/bmkgen_out/" + Path(rd).name + "/artifacts/")
    assert job["rig"]["usd"] == "/geniesim_assets/robot/r.usda"                      # mirrored asset: unchanged
    assert "artifacts/s1_annotate/cola/asset.usda" in sent
    assert res[0]["assets"]["cola"]["usd"] == "/geniesim_assets/bmkgen_out/proj/artifacts/s1_annotate/cola/asset.usda"
    assert "timeout -k 10" in cmds[1] and "_results_$1.json ] && return 0" in cmds[1] and cmds[-1].startswith("cleanup ")
    results["assets"] = {"cola": {"tests": {"settle": {"pass": False}, "incline": {"pass": False}}}}
    cmds.clear()
    assert R.run(ctx, _jobs(), {"host": "mm-dev4"}, log=lambda *_: None) == [None]   # nothing passed: broken scene
    results["assets"] = {}                                                            # process died before cola
    cmds.clear()
    assert R.run(ctx, _jobs(), {"host": "mm-dev4"}, log=lambda *_: None) == [None]


def test_out_dir_outside_assets_root(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.out = tmp_path / "elsewhere"
    with pytest.raises(RuntimeError):
        R.run(ctx, _jobs(), {"host": "mm-dev4"}, log=lambda *_: None)


def test_digest_mismatch_aborts(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    (a / "x.usda").write_text("1")
    r = tmp_path / "r.usda"
    r.write_text("robot")
    want = R.digest({"cola": str(a)}, str(r))
    f = tmp_path / "d.json"
    f.write_text(json.dumps({"want": want, "asset_dirs": {"cola": str(a)}, "robot": str(r)}))
    R._check_digest(str(f))                                                           # same content: passes
    (a / "x.usda").write_text("2")
    with pytest.raises(SystemExit):
        R._check_digest(str(f))
