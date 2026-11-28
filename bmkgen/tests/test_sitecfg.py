"""bmkgen/sitecfg.py: lookup order, deep merge, {var} expansion, the derived s5 / s1b remote config and the shell
exports; the built-in defaults equal sites/maxinsights_ws.yaml and the constants the code had before the site file."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from bmkgen import sitecfg

REPO = Path(__file__).resolve().parents[2]
SIM = "/mnt/training/robot_learning/users/yelin/sim"


@pytest.fixture
def site(monkeypatch, tmp_path):
    """point the lookup at a temp HOME (no user file) and reload after the test"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("BMKGEN_SITE", raising=False)
    sitecfg.reload()
    yield tmp_path
    monkeypatch.undo()
    sitecfg.reload()


def test_defaults_equal_workstation_file(site):
    assert sitecfg.site_file() is None and sitecfg.source() == "<built-in defaults>"
    assert sitecfg.load_file(REPO / "sites" / "maxinsights_ws.yaml") == sitecfg.DEFAULTS


def test_defaults_are_the_old_constants(site):
    """the values s5_remote / s1b_remote / llm / the tests hard-coded before 2026-11-28"""
    rd = sitecfg.remote_defaults()
    assert set(rd) == {"mm-dev4"}
    m = rd["mm-dev4"]
    assert m["python"] == f"{SIM}/venvs/bmkgen/bin/python"
    assert m["isaac_python"] == f"{SIM}/bin/geniesim-host-env.sh python3"
    assert m["root"] == f"{SIM}/tmp"
    assert m["path_map"] == [["/home/yelin/codes/genie_sim_assets", f"{SIM}/genie_sim_assets"],
                             ["/home/yelin/codes/genie_sim", f"{SIM}/codes/genie_sim"]]
    assert m["isaac_path_map"] == [["/home/yelin/codes/genie_sim_assets", "/geniesim_assets"]]
    assert (m["workers"], m["verify_procs"]) == (64, 48)
    assert m["host_env"] == f"{SIM}/bin/geniesim-host-env.sh"
    assert m["genie_versions"] == f"{SIM}/genie_sim_versions"
    assert sitecfg.path("assets_root") == "/home/yelin/codes/genie_sim_assets"
    assert sitecfg.path("bmk_mirror") == "/home/yelin/codes/genie_sim/output/maxinsights_sim_self"
    assert sitecfg.get("container.name") == "geniesim4"
    assert sitecfg.container_path_map() == [["/home/yelin/codes/genie_sim_assets", "/geniesim_assets"],
                                            ["/home/yelin/codes/genie_sim", "/workspace"]]
    assert sitecfg.host("p110")["ssh"] == "root@47.85.126.110" and sitecfg.host("p110")["gpus"] == [0, 2, 3, 6, 7]
    assert sitecfg.get("llm.gcp.credentials") == str(site / ".config/gcloud/application_default_credentials.json")


def test_remote_modules_read_the_site(site):
    from bmkgen import s1b_remote, s5_remote
    assert s5_remote.REMOTE_DEFAULTS == sitecfg.remote_defaults()
    assert s1b_remote.ASSETS_HOST == "/home/yelin/codes/genie_sim_assets"
    assert s1b_remote.HOST_ENV == {"mm-dev4": f"{SIM}/bin/geniesim-host-env.sh"}


def test_user_file_merges_over_defaults(site):
    f = site / ".config" / "bmkgen" / "site.yaml"
    f.parent.mkdir(parents=True)
    f.write_text(yaml.safe_dump({
        "name": "colleague",
        "paths": {"genie_sim": "{home}/gs", "assets_root": "/data/assets"},
        "container": {"name": "gs_isaac"},
        "hosts": {"p110": None, "box": {"ssh": "me@box", "sim_root": "/srv/sim",
                                        "bmkgen_python": "{sim_root}/venv/bin/python", "tmp_root": "{sim_root}/tmp",
                                        "path_map": [["{assets_root}", "{sim_root}/assets"]]}},
    }))
    sitecfg.reload()
    assert sitecfg.site_file() == f
    assert sitecfg.path("genie_sim") == f"{site}/gs"
    assert sitecfg.path("bmk_mirror") == f"{site}/gs/output/maxinsights_sim_self"     # default follows genie_sim
    assert sitecfg.get("container.name") == "gs_isaac" and sitecfg.get("container.user") == "isaac-sim"
    assert sitecfg.container_path_map() == [["/data/assets", "/geniesim_assets"], [f"{site}/gs", "/workspace"]]
    assert "p110" not in sitecfg.get("hosts") and "mm-dev4" in sitecfg.get("hosts")
    rd = sitecfg.remote_defaults()["box"]
    assert rd == {"python": "/srv/sim/venv/bin/python", "root": "/srv/sim/tmp",
                  "path_map": [["/data/assets", "/srv/sim/assets"]], "isaac_path_map": []}


def test_env_var_wins_and_missing_file_fails(site, monkeypatch):
    (site / ".config" / "bmkgen").mkdir(parents=True)
    (site / ".config" / "bmkgen" / "site.yaml").write_text("name: user\n")
    monkeypatch.setenv("BMKGEN_SITE", "sites/maxinsights_ws.yaml")       # relative to the repo
    assert sitecfg.reload()["name"] == "maxinsights_ws"
    monkeypatch.setenv("BMKGEN_SITE", str(site / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        sitecfg.reload()


def test_example_site_parses(site, monkeypatch):
    monkeypatch.setenv("BMKGEN_SITE", str(REPO / "sites" / "example.yaml"))
    s = sitecfg.reload()
    assert s["paths"]["genie_sim"] == f"{site}/codes/genie_sim" and s["hosts"] == {}


def test_shell_env(site):
    e = sitecfg.shell_env()
    assert e["BMKGEN_CONTAINER"] == "geniesim4" and e["BMKGEN_SIM"] == SIM
    assert e["BMKGEN_P110"] == "root@47.85.126.110" and e["BMKGEN_MMDEV4"] == "mm-dev4"
    assert e["BMKGEN_CTR_TO_WS"] == "/geniesim_assets=/home/yelin/codes/genie_sim_assets /workspace=/home/yelin/codes/genie_sim"
    out = subprocess.run([sys.executable, "-m", "bmkgen.sitecfg", "env"], cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, "HOME": str(site)}, check=True).stdout
    assert "export BMKGEN_CONTAINER=geniesim4" in out


def test_site_file_is_not_a_stage_input_change(site):
    """editing a site YAML never changes a stage hash: only .py files under bmkgen/ are hashed"""
    from bmkgen import pipeline
    files = pipeline._code_closure(Path(pipeline.PKG / "stages" / "s5_layout.py"), [])
    assert all(f.suffix == ".py" for f in files)
