"""bmkgen/sitecfg.py: lookup order, deep merge, {var} expansion, the derived s5 / s1b remote config and the shell
exports; the built-in defaults (one machine) and the anonymised lab site of the tests (fixtures/site_lab.yaml)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bmkgen import sitecfg

REPO = Path(__file__).resolve().parents[2]
LEFT = re.compile(r"\{(home|genie_sim|assets_root|bmk_repo|bmk_mirror)\}")   # unexpanded site variables
SIM = "/shared/sim"
LAB = Path(__file__).resolve().parent / "fixtures" / "site_lab.yaml"


@pytest.fixture
def site(monkeypatch, tmp_path):
    """point the lookup at a temp HOME (no user file) and reload after the test"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("BMKGEN_SITE", raising=False)
    sitecfg.reload()
    yield tmp_path
    monkeypatch.undo()
    sitecfg.reload()


@pytest.fixture
def lab(site, monkeypatch):
    """the anonymised lab site (remote hosts, aliases), temp HOME"""
    monkeypatch.setenv("BMKGEN_SITE", str(LAB))
    sitecfg.reload()
    yield site


def test_defaults_are_one_machine(site):
    assert sitecfg.site_file() is None and sitecfg.source() == "<built-in defaults>"
    assert sitecfg.get("hosts") == {} and sitecfg.accept_host() == "local" and sitecfg.remote_defaults() == {}
    assert sitecfg.path("bmk_repo") == f"{sitecfg.REPO}/../evaluate_sim_bmk"
    assert sitecfg.path("assets_root") == f"{site}/genie_sim_assets"


def test_defaults_are_the_old_constants(lab):
    """the values s5_remote / s1b_remote / llm / the tests hard-coded before 2026-11-28"""
    rd = sitecfg.remote_defaults()
    assert set(rd) == {"gpu4", "gpu8b"}
    m = rd["gpu4"]
    assert m["python"] == f"{SIM}/venvs/bmkgen/bin/python"
    assert m["isaac_python"] == f"{SIM}/bin/geniesim-host-env.sh python3"
    assert m["root"] == f"{SIM}/tmp"
    assert m["path_map"] == [["/data/genie_sim_assets", f"{SIM}/genie_sim_assets"],
                             ["/data/genie_sim", f"{SIM}/codes/genie_sim"]]
    assert m["isaac_path_map"] == [["/data/genie_sim_assets", "/geniesim_assets"]]
    assert (m["workers"], m["verify_procs"]) == (64, 48)
    assert m["host_env"] == f"{SIM}/bin/geniesim-host-env.sh"
    assert m["genie_versions"] == f"{SIM}/genie_sim_versions"
    assert sitecfg.path("assets_root") == "/data/genie_sim_assets"
    assert sitecfg.path("bmk_mirror") == "/data/genie_sim/output/evaluate_sim_bmk"
    assert sitecfg.get("container.name") == "geniesim4"
    assert sitecfg.container_path_map() == [["/data/genie_sim_assets", "/geniesim_assets"],
                                            ["/data/genie_sim", "/workspace"]]
    assert sitecfg.host("gpu8")["ssh"] == "root@203.0.113.10" and sitecfg.host("gpu8")["gpus"] == [0, 2, 3, 6, 7]
    assert sitecfg.host("cloud8") == sitecfg.host("gpu8") and sitecfg.canon_host("devbox4") == "gpu4"   # old names: aliases
    assert sitecfg.batch_gpus() == {"gpu8": "0 2 3 6 7", "gpu4": "0 1 2 3", "gpu8b": "1 2 3 4 5 7"}           # sim_batch DEFAULT_GPUS before
    assert sitecfg.batch_max_slots() == {"gpu4": 3, "gpu8b": 3}                            # DEFAULT_HOST_SLOTS before
    assert sitecfg.forbidden_gpus("gpu8") == ["1", "4", "5"] and sitecfg.accept_host() == "gpu4"   # cloud8 (gpu8) retired 2026-11-30
    assert sitecfg.get("llm.gcp.credentials") == str(lab / ".config/gcloud/application_default_credentials.json")


def test_remote_modules_read_the_site(lab):
    from bmkgen import s1b_remote, s5_remote
    assert s5_remote.REMOTE_DEFAULTS == sitecfg.remote_defaults()
    assert s1b_remote.ASSETS_HOST == "/data/genie_sim_assets"
    assert s1b_remote.HOST_ENV == {h: f"{SIM}/bin/geniesim-host-env.sh" for h in ("gpu4", "gpu8b")}


def test_user_file_merges_over_defaults(site):
    f = site / ".config" / "bmkgen" / "site.yaml"
    f.parent.mkdir(parents=True)
    f.write_text(yaml.safe_dump({
        "name": "colleague",
        "paths": {"genie_sim": "{home}/gs", "assets_root": "/data/assets"},
        "container": {"name": "gs_isaac"},
        "hosts": {"gpu8": None, "box": {"ssh": "me@box", "sim_root": "/srv/sim",
                                        "bmkgen_python": "{sim_root}/venv/bin/python", "tmp_root": "{sim_root}/tmp",
                                        "path_map": [["{assets_root}", "{sim_root}/assets"]]}},
    }))
    sitecfg.reload()
    assert sitecfg.site_file() == f
    assert sitecfg.path("genie_sim") == f"{site}/gs"
    assert sitecfg.path("bmk_mirror") == f"{site}/gs/output/evaluate_sim_bmk"     # default follows genie_sim
    assert sitecfg.get("container.name") == "gs_isaac" and sitecfg.get("container.user") == "isaac-sim"
    assert sitecfg.container_path_map() == [["/data/assets", "/geniesim_assets"], [f"{site}/gs", "/workspace"]]
    assert "gpu8" not in sitecfg.get("hosts") and set(sitecfg.get("hosts")) == {"box"}
    rd = sitecfg.remote_defaults()["box"]
    assert rd == {"ssh": "me@box", "python": "/srv/sim/venv/bin/python", "root": "/srv/sim/tmp",
                  "path_map": [["/data/assets", "/srv/sim/assets"]], "isaac_path_map": []}


def test_env_var_wins_and_missing_file_fails(site, monkeypatch):
    (site / ".config" / "bmkgen").mkdir(parents=True)
    (site / ".config" / "bmkgen" / "site.yaml").write_text("name: user\n")
    monkeypatch.setenv("BMKGEN_SITE", "bmkgen/tests/fixtures/site_lab.yaml")       # relative to the repo
    assert sitecfg.reload()["name"] == "lab_ws"
    monkeypatch.setenv("BMKGEN_SITE", str(site / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        sitecfg.reload()


def test_example_site_parses(site, monkeypatch):
    monkeypatch.setenv("BMKGEN_SITE", str(REPO / "sites" / "example.yaml"))
    s = sitecfg.reload()
    assert s["paths"]["genie_sim"] == f"{REPO}/../evaluate_sim_bmk/genie_sim_maxinsights" and s["hosts"] == {}


def test_shell_env(lab):
    e = sitecfg.shell_env()
    assert e["BMKGEN_CONTAINER"] == "geniesim4" and e["BMKGEN_SIM"] == SIM
    assert e["BMKGEN_DEVBOX_SSH"] == "devbox4" and "BMKGEN_P110" not in e      # ssh alias of the 4-GPU devbox (site data)
    assert e["BMKGEN_CTR_TO_WS"] == "/geniesim_assets=/data/genie_sim_assets /workspace=/data/genie_sim"
    out = subprocess.run([sys.executable, "-m", "bmkgen.sitecfg", "env"], cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, "HOME": str(lab)}, check=True).stdout
    assert "export BMKGEN_CONTAINER=geniesim4" in out


def test_site_file_is_not_a_stage_input_change(site):
    """editing a site YAML never changes a stage hash: only .py files under bmkgen/ are hashed"""
    from bmkgen import pipeline
    files = pipeline._code_closure(Path(pipeline.PKG / "stages" / "s5_layout.py"), [])
    assert all(f.suffix == ".py" for f in files)


SIM_HOST_RUN_BEFORE = {   # tools/sim_host_run.sh host block before the site (integ 507d43a)
    "gpu8": {"P": "root@203.0.113.10", "SIM": "/srv/sim", "KIND": "ctr", "RPY": "/opt/conda/bin/python3.10",
             "CHOWN": "1234:1234", "DEF_GPUS": "0 2 3 6 7", "FORBIDDEN_GPUS": "1 4 5",
             "CTR_TO_HOST": "/geniesim_assets=/srv/sim/genie_sim_assets /workspace=/srv/sim/genie_sim",
             "ROOTFS": "/srv/geniesim4/rootfs", "IMAGE_CONFIG": "/srv/geniesim4/config.json",
             "GENIE_VERSIONS": "/srv/sim/genie_sim_versions"},
    "gpu4": {"P": "devbox4", "SIM": SIM, "KIND": "hostenv", "RPY": "python3", "CHOWN": "", "DEF_GPUS": "0 1 2 3",
                "FORBIDDEN_GPUS": "",
                "CTR_TO_HOST": f"/geniesim_assets={SIM}/genie_sim_assets /workspace={SIM}/codes/genie_sim",
                "GENIE_VERSIONS": f"{SIM}/genie_sim_versions"},
}


def test_sim_host_shell_matches_sim_host_run(lab):
    for name, want in SIM_HOST_RUN_BEFORE.items():
        got = sitecfg.sim_host_shell(name)
        assert {k: got[k] for k in want} == want, name
        assert got["CTR_TO_WS_SITE"] == "/geniesim_assets=/data/genie_sim_assets /workspace=/data/genie_sim"
    with pytest.raises(KeyError):
        sitecfg.sim_host_shell("nope")
    if not os.environ.get("BMKGEN_TEST_SSH"):
        return                       # --info also checks that the host answers over ssh: only where the lab hosts exist
    info = subprocess.run(["bash", str(REPO / "tools" / "sim_host_run.sh"), "--info"], capture_output=True, text=True,
                          env={**os.environ, "HOME": str(lab), "BMKGEN_SIMHOST": "devbox4", "BMKGEN_PY": sys.executable},
                          check=True).stdout
    assert f"SIM={SIM}" in info and "GPUS=0 1 2 3" in info and "P=devbox4" in info


def test_expand_project(lab):
    d = {"name": "x", "out": "{assets_root}/bmkgen_out/x", "scene": {"usd": "{assets_root}/s.usda", "note": "{not_a_var}"},
         "robot": {"urdf": "{genie_sim}/r.urdf"}, "assets": [{"id": "a", "path": "{home}/a.usd"}]}
    e = sitecfg.expand_project(d)
    assert e["out"] == "/data/genie_sim_assets/bmkgen_out/x" and e["scene"]["note"] == "{not_a_var}"
    assert e["robot"]["urdf"] == "/data/genie_sim/r.urdf" and e["assets"][0]["path"] == f"{lab}/a.usd"
    assert e["path_map"] == sitecfg.container_path_map()
    assert e["external"] == {"bmk_repo": str(sitecfg.REPO / "evaluate_sim_bmk"),
                             "bmk_mirror": "/data/genie_sim/output/evaluate_sim_bmk",
                             "genie_sim": "/data/genie_sim"}
    absolute = {"name": "y", "path_map": [["/a", "/b"]], "external": {"bmk_repo": "/r", "bmk_mirror": "/m", "genie_sim": "/g"}}
    assert sitecfg.expand_project(absolute) == absolute                       # absolute projects come back unchanged


def test_projects_expand_to_the_old_absolute_paths(lab):
    """the g2m_orange fixture uses site variables; with the lab site it loads as the absolute-path file did"""
    from bmkgen.pipeline import Project
    f = Project.load(REPO / "bmkgen" / "tests" / "fixtures" / "g2m_orange" / "project.yaml").raw
    assert f["out"] == "/data/genie_sim_assets/bmkgen_out/fx_g2m_orange" and not LEFT.search(json.dumps(f))


def test_colleague_site_without_hosts(site, monkeypatch):
    monkeypatch.setenv("BMKGEN_SITE", str(REPO / "sites" / "example.yaml"))
    sitecfg.reload()
    assert sitecfg.accept_host() == "local" and sitecfg.batch_gpus() == {} and sitecfg.remote_defaults() == {}
    from bmkgen import robot_api
    if robot_api.find_preset("r1pro")[0] is None:
        pytest.skip("R1 Pro plugin not installed (robots/galaxea_r1pro/)")
    from bmkgen.pipeline import Project
    k = Project.load(REPO / "projects" / "hotel_tidy" / "hotel_tidy_mid_r1pro.yaml").raw
    assert k["out"] == f"{site}/genie_sim_assets/bmkgen_out/20261215_hotel_tidy/hotel_tidy_mid_r1pro"
    assert k["path_map"][1] == [f"{REPO}/../evaluate_sim_bmk/genie_sim_maxinsights", "/workspace"]


def test_site_modules_are_not_stage_inputs():
    from bmkgen import pipeline
    assert {"s5_remote.py", "sitecfg.py"} <= pipeline._NOT_INPUTS
