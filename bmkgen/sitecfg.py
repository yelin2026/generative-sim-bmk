"""Machine-specific settings in one place ("site"): where genie_sim and its assets live, the Isaac container, the
remote sim hosts (ssh target, remote roots, path maps, GPU allowlists, slots), the cuRobo venv and the LLM credentials.

Lookup (first hit wins, later ones are not merged):
  1. $BMKGEN_SITE                       a YAML file (absolute, or relative to the repo, e.g. sites/maxinsights_ws.yaml)
  2. ~/.config/bmkgen/site.yaml
  3. none: the built-in DEFAULTS below = today's MaxInsights workstation (sites/maxinsights_ws.yaml holds the same values,
     bmkgen/tests/test_sitecfg.py keeps the two equal), so code that reads the site behaves exactly as before the site existed.
A site file is deep-merged over DEFAULTS (dicts merge key by key, lists and scalars replace), so a file only needs the
keys that differ. `hosts: {gpu8: null}` removes a host. Strings may use {home}, {repo} (this checkout), {genie_sim}, {assets_root} and, inside a
host entry, {sim_root}; ~ is expanded.

    python -m bmkgen.sitecfg show            # resolved site (which file, merged values)
    python -m bmkgen.sitecfg check           # do the paths exist, is the container running, ADC present, ssh reachable (-s)
    python -m bmkgen.sitecfg env             # shell exports for tools/*.sh (BMKGEN_CONTAINER, BMKGEN_SIM, ...)

Not a stage input: the site says where things are, not how a stage computes (remote results equal local ones by design).
Read-only at runtime: get() caches the merged dict per process; reload() for tests.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
USER_FILE = Path("~/.config/bmkgen/site.yaml")

# Today's values (2026-11-28) of the constants that used to be spread over the code; see docs/SITE.md for which
# file:line each key replaces.
DEFAULTS: Dict[str, Any] = {
    "name": "maxinsights_ws",
    "paths": {
        "genie_sim": "/home/yelin/codes/genie_sim",                     # genie_sim checkout (= /workspace in the container)
        "assets_root": "/home/yelin/codes/genie_sim_assets",            # genie_sim assets (= /geniesim_assets in the container)
        "bmk_repo": "{repo}/evaluate_sim_bmk",                       # evaluate_sim_bmk submodule (bmk spec, judge hook, runner)
        "bmk_mirror": "{genie_sim}/output/evaluate_sim_bmk",       # the copy the container runs
        "g1_loco": "{repo}/evaluate_sim_bmk/unitree_g1_loco",       # Unitree G1 locomotion (robot.preset g1): nested submodule
        "curobo_python": "/home/yelin/codes/venvs/curobo_bmk/bin/python",   # optional cuRobo venv (requirements-curobo.txt)
        "scene_cache": "~/.cache/bmkgen/scene_cloud",
    },
    "container": {                                                      # local Isaac Sim (tools/run_in_isaac.sh)
        "name": "geniesim4",
        "user": "isaac-sim",
        "path_map": [["{assets_root}", "/geniesim_assets"], ["{genie_sim}", "/workspace"]],
    },
    "llm": {
        "backend": "gemini",
        "gcp": {"credentials": "~/.config/gcloud/application_default_credentials.json",   # ADC file (gcloud auth application-default login)
                "project": None,                                        # None: the ADC file's quota_project_id
                "location": "global"},
    },
    "accept_host": "gpu4",                                              # bmkgen.cli accept --host default; "local" (or a host
                                                                        # missing from hosts) = s7-s9 in the local container
    "hosts": {                                                          # remote sim hosts by the name used in --host / layout.host
        "gpu8": {                                                       # 8-GPU cloud host, ctr containers on a shared geniesim4 rootfs
            "ssh": "root@47.85.126.110",
            "kind": "ctr",
            "sim_root": "/mnt/data/yelin/sim",
            "rootfs": "/mnt/data/yelin/geniesim4/rootfs",
            "image_config": "/mnt/data/yelin/geniesim4/config.json",
            "host_python": "/mnt/data/conda/bin/python3.10",            # python on the host itself (parses image_config)
            "chown": "1234:1234",
            "path_map": [["{assets_root}", "{sim_root}/genie_sim_assets"], ["{genie_sim}", "{sim_root}/genie_sim"]],
            "genie_versions": "{sim_root}/genie_sim_versions",
            "gpus": [0, 2, 3, 6, 7],                                    # GPUs we may use
            "forbidden_gpus": [1, 4, 5],                                # other people's GPUs: refuse even when asked
        },
        "gpu4": {                                                       # 4-GPU devbox, geniesim4 image in host mode
            "ssh": "mm-dev4",                                           # ~/.ssh/config alias
            "kind": "hostenv",
            "sim_root": "/mnt/training/robot_learning/users/yelin/sim",
            "host_python": "python3",
            "bmkgen_python": "{sim_root}/venvs/bmkgen/bin/python",       # host venv for s5 sampling (numpy/scipy/shapely/trimesh/pxr)
            "isaac_python": "{sim_root}/bin/geniesim-host-env.sh python3",
            "host_env": "{sim_root}/bin/geniesim-host-env.sh",
            "tmp_root": "{sim_root}/tmp",                               # s5 / s1b job dirs (created and removed per call)
            "genie_versions": "{sim_root}/genie_sim_versions",          # genie_sim version dirs (sim_version, sim_host_run.sh --genie-sync)
            "path_map": [["{assets_root}", "{sim_root}/genie_sim_assets"], ["{genie_sim}", "{sim_root}/codes/genie_sim"]],
            "isaac_path_map": [["{assets_root}", "/geniesim_assets"]],
            "gpus": [0, 1, 2, 3],
            "forbidden_gpus": [],
            "max_slots_per_gpu": 3,                                     # batch cap when --host-slots does not name it (pid limit)
            "s5_workers": 64,                                           # devbox pid limit, see s5_remote
            "s5_verify_procs": 48,
        },
        "gpu4b": {                                                    # second 4-GPU devbox (12-01), same CPFS sim_root as gpu4
            "ssh": "mm-dev4b",                                          # ~/.ssh/config alias
            "kind": "hostenv",
            "sim_root": "/mnt/training/robot_learning/users/yelin/sim",
            "host_python": "python3",
            "bmkgen_python": "{sim_root}/venvs/bmkgen/bin/python",       # host venv for s5 sampling (numpy/scipy/shapely/trimesh/pxr)
            "isaac_python": "{sim_root}/bin/geniesim-host-env.sh python3",
            "host_env": "{sim_root}/bin/geniesim-host-env.sh",
            "tmp_root": "{sim_root}/tmp",                               # s5 / s1b job dirs (created and removed per call)
            "genie_versions": "{sim_root}/genie_sim_versions",          # genie_sim version dirs (sim_version, sim_host_run.sh --genie-sync)
            "path_map": [["{assets_root}", "{sim_root}/genie_sim_assets"], ["{genie_sim}", "{sim_root}/codes/genie_sim"]],
            "isaac_path_map": [["{assets_root}", "/geniesim_assets"]],
            "gpus": [0, 1, 2, 3],
            "forbidden_gpus": [],
            "max_slots_per_gpu": 3,                                     # batch cap when --host-slots does not name it (pid limit)
            "s5_workers": 64,                                           # devbox pid limit, see s5_remote
            "s5_verify_procs": 48,
        },
        "gpu8b": {                                                    # 8-GPU devbox mm-dev8 (12-07, R1 Pro BMKs), same CPFS sim_root
            "ssh": "mm-dev8",
            "kind": "hostenv",
            "sim_root": "/mnt/training/robot_learning/users/yelin/sim",
            "host_python": "python3",
            "bmkgen_python": "{sim_root}/venvs/bmkgen/bin/python",
            "isaac_python": "{sim_root}/bin/geniesim-host-env.sh python3",
            "host_env": "{sim_root}/bin/geniesim-host-env.sh",
            "tmp_root": "{sim_root}/tmp",
            "genie_versions": "{sim_root}/genie_sim_versions",
            "path_map": [["{assets_root}", "{sim_root}/genie_sim_assets"], ["{genie_sim}", "{sim_root}/codes/genie_sim"]],
            "isaac_path_map": [["{assets_root}", "/geniesim_assets"]],
            "gpus": [1, 2, 3, 4, 5, 7],
            "forbidden_gpus": [0, 6],
            "max_slots_per_gpu": 3,
            "s5_workers": 64,
            "s5_verify_procs": 48,
        },
    },
    "host_aliases": {"p110": "gpu8", "mm-dev4": "gpu4", "mm-dev4b": "gpu4b"},     # names these hosts had before 2026-11-30 (old project files / commands)
}

_cache: Optional[Dict[str, Any]] = None
_source: Optional[str] = None


def site_file() -> Optional[Path]:
    """the site file in use, or None (built-in DEFAULTS)"""
    env = os.environ.get("BMKGEN_SITE", "").strip()
    if env:
        p = Path(env).expanduser()
        if not p.is_absolute() and not p.exists():
            p = REPO / p
        if not p.is_file():
            raise FileNotFoundError(f"BMKGEN_SITE={env}: no such file")
        return p
    u = USER_FILE.expanduser()
    return u if u.is_file() else None


def _merge(base: Any, over: Any) -> Any:
    if isinstance(base, dict) and isinstance(over, dict):
        out = dict(base)
        for k, v in over.items():
            if v is None and isinstance(base.get(k), dict):
                out.pop(k, None)                     # `hosts: {gpu8: null}` drops an inherited entry
            else:
                out[k] = _merge(base.get(k), v)
        return out
    return copy.deepcopy(over)


_VAR = re.compile(r"\{(\w+)\}")


def _expand(v: Any, vars_: Dict[str, str]) -> Any:
    if isinstance(v, str):
        s = _VAR.sub(lambda m: vars_.get(m.group(1), m.group(0)), v)
        return os.path.expanduser(s) if s.startswith("~") else s
    if isinstance(v, list):
        return [_expand(x, vars_) for x in v]
    if isinstance(v, dict):
        return {k: _expand(x, vars_) for k, x in v.items()}
    return v


def resolve(raw: Dict[str, Any]) -> Dict[str, Any]:
    """expand {vars} and ~ of a merged site dict"""
    home = str(Path.home())
    paths0 = raw.get("paths") or {}
    base = {"home": home, "repo": str(REPO), "create_bmk": str(REPO)}   # create_bmk: old name of {repo}
    base["genie_sim"] = _expand(paths0.get("genie_sim", ""), base)
    base["assets_root"] = _expand(paths0.get("assets_root", ""), base)
    out = {k: _expand(v, base) for k, v in raw.items() if k != "hosts"}
    out["hosts"] = {}
    for name, h in (raw.get("hosts") or {}).items():
        if not h:
            continue
        hv = dict(base, sim_root=_expand(h.get("sim_root", ""), base))
        out["hosts"][name] = _expand(h, hv)
    return out


def load_file(path: Path) -> Dict[str, Any]:
    text = Path(path).read_text()
    try:
        import yaml
        d = yaml.safe_load(text) or {}
    except ImportError:
        d = json.loads(text)
    if not isinstance(d, dict):
        raise ValueError(f"{path}: a site file is a mapping")
    return d


def get(key: Optional[str] = None, default: Any = None) -> Any:
    """the resolved site, or one value by dotted key ("paths.assets_root", "hosts.gpu8.ssh")"""
    global _cache, _source
    if _cache is None:
        f = site_file()
        raw = _merge(DEFAULTS, load_file(f)) if f else copy.deepcopy(DEFAULTS)
        _cache, _source = resolve(raw), (str(f) if f else "<built-in defaults>")
    if key is None:
        return _cache
    cur: Any = _cache
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def source() -> str:
    get()
    return _source or ""


def reload() -> Dict[str, Any]:
    global _cache, _source
    _cache, _source = None, None
    return get()


def canon_host(name: str) -> str:
    """the site's name for a host: site host_aliases map old names (e.g. of an older project file) to current ones"""
    n = str(name or "").strip()
    return (get("host_aliases") or {}).get(n, n)


def host(name: str) -> Dict[str, Any]:
    """one remote host entry ({} when the site does not know it); old names through host_aliases"""
    return dict(get("hosts", {}).get(canon_host(name)) or {})


def path(name: str) -> str:
    return get(f"paths.{name}", "") or ""


def container_path_map() -> List[List[str]]:
    return [list(p) for p in get("container.path_map", [])]


def remote_defaults() -> Dict[str, dict]:
    """s5_remote / s1b_remote per-host config ({python, isaac_python, root, path_map, ...}) of every host that has a
    bmkgen venv (the keys s5_remote.REMOTE_DEFAULTS had)"""
    out = {}
    for name, h in get("hosts", {}).items():
        if not h.get("bmkgen_python"):
            continue
        c = {"ssh": h.get("ssh") or name, "python": h["bmkgen_python"], "isaac_python": h.get("isaac_python"),
             "root": h.get("tmp_root"),
             "path_map": h.get("path_map") or [], "isaac_path_map": h.get("isaac_path_map") or [],
             "genie_versions": h.get("genie_versions")}
        if h.get("host_env"):
            c["host_env"] = h["host_env"]
        if h.get("s5_workers") is not None:
            c["workers"] = int(h["s5_workers"])
        if h.get("s5_verify_procs") is not None:
            c["verify_procs"] = int(h["s5_verify_procs"])
        out[name] = {k: v for k, v in c.items() if v is not None}
    return out


def shell_env(devbox: Optional[str] = None) -> Dict[str, str]:
    """environment for the shell tools (the variables they already read; unset ones keep the script defaults)"""
    e = {"BMKGEN_CONTAINER": get("container.name", ""), "BMKGEN_CONTAINER_USER": get("container.user", ""),
         "BMKGEN_GENIE_SIM": path("genie_sim")}
    # sim_host_run.sh: container mount point -> this machine's dir
    e["BMKGEN_CTR_TO_WS"] = " ".join(f"{c}={h}" for h, c in sorted(container_path_map(), key=lambda p: p[1]))
    d = host(devbox or devbox_host() or "")
    if d.get("sim_root"):
        e["BMKGEN_SIM"] = d["sim_root"]
    if d.get("ssh"):
        e["BMKGEN_DEVBOX_SSH"] = d["ssh"]
    if d.get("gpus"):
        e["BMKGEN_DEVBOX_GPUS"] = " ".join(str(g) for g in d["gpus"])
    return {k: str(v) for k, v in e.items() if v}


PROJECT_VARS = ("home", "genie_sim", "assets_root", "bmk_repo", "bmk_mirror", "g1_loco")


def project_vars() -> Dict[str, str]:
    v = {k: path(k) for k in PROJECT_VARS if k != "home"}
    v["home"] = str(Path.home())
    return v


def expand_project(d: Dict[str, Any]) -> Dict[str, Any]:
    """a project dict with {genie_sim} {assets_root} {bmk_repo} {bmk_mirror} {g1_loco} {home} replaced by the site's values
    (other {...} text is left alone), path_map defaulting to the site's container.path_map and external.{bmk_repo,
    bmk_mirror, genie_sim} to the site paths. A project written with absolute paths comes back unchanged."""
    v = project_vars()
    out = _expand(d, v)
    if "path_map" not in out:
        out["path_map"] = container_path_map()
    ext = dict(out.get("external") or {})
    for k in ("bmk_repo", "bmk_mirror", "genie_sim"):
        if not ext.get(k) and v.get(k):
            ext[k] = v[k]
    out["external"] = ext
    return out


def batch_gpus() -> Dict[str, str]:
    """tools/sim_batch.py DEFAULT_GPUS: host -> "0 2 3 6 7" """
    return {n: " ".join(str(g) for g in h.get("gpus") or []) for n, h in get("hosts", {}).items()}


def batch_max_slots() -> Dict[str, int]:
    """tools/sim_batch.py DEFAULT_HOST_SLOTS: per-host cap of slots per GPU"""
    return {n: int(h["max_slots_per_gpu"]) for n, h in get("hosts", {}).items() if h.get("max_slots_per_gpu")}


def forbidden_gpus(name: str) -> List[str]:
    return [str(g) for g in host(name).get("forbidden_gpus") or []]


def devbox_host() -> Optional[str]:
    """the first host-mode (no containers) host: where tools/devbox_run.sh drives from"""
    return next((n for n, h in get("hosts", {}).items() if h.get("kind") == "hostenv"), None)


def accept_host() -> str:
    h = get("accept_host") or "local"
    hs = [x.strip() for x in str(h).split(",") if x.strip()]
    hs = [canon_host(x) for x in hs]
    return ",".join(hs) if hs and all(x in get("hosts", {}) for x in hs) else "local"


def ctr_to_host(name: str) -> List[List[str]]:
    """container mount point -> that host's dir (sim_host_run.sh CTR_TO_HOST), from container.path_map + the host's
    path_map: [[/geniesim_assets, <sim_root>/genie_sim_assets], [/workspace, ...]]"""
    hm = {a.rstrip("/"): b for a, b in host(name).get("path_map") or []}
    return [[c, hm[h.rstrip("/")]] for h, c in container_path_map() if h.rstrip("/") in hm]


def sim_host_shell(name: str) -> Dict[str, str]:
    """the settings tools/sim_host_run.sh needs for BMKGEN_SIMHOST=name (shell variable -> value)"""
    h = host(name)
    if not h or h.get("kind") not in ("ctr", "hostenv"):
        raise KeyError(f"unknown sim host {name!r} (site hosts: {', '.join(get('hosts', {})) or 'none'})")
    ctr = ctr_to_host(name)
    return {"P": h.get("ssh") or name, "SIM": h.get("sim_root", ""), "KIND": h["kind"],
            "RPY": h.get("host_python") or "python3", "CHOWN": h.get("chown") or "",
            "DEF_GPUS": " ".join(str(g) for g in h.get("gpus") or []),
            "FORBIDDEN_GPUS": " ".join(forbidden_gpus(name)),
            "CTR_TO_HOST": " ".join(f"{c}={d}" for c, d in ctr),
            "ROOTFS": h.get("rootfs") or "", "IMAGE_CONFIG": h.get("image_config") or "",
            "GENIE_VERSIONS": h.get("genie_versions") or f"{h.get('sim_root', '')}/genie_sim_versions",
            "CTR_TO_WS_SITE": " ".join(f"{c}={hp}" for hp, c in container_path_map())}


# ----------------------------------------------------------------------------- CLI
def check(ssh: bool = False) -> List[tuple]:
    """[(ok, what, detail)] for the things a run needs on this machine"""
    rows = []

    def row(ok, what, detail=""):
        rows.append((bool(ok), what, detail))

    for k in ("genie_sim", "assets_root", "bmk_repo", "bmk_mirror"):
        p = path(k)
        row(p and Path(p).exists(), f"paths.{k}", p)
    p = path("curobo_python")
    row(True, "paths.curobo_python (optional)", f"{p} {'found' if p and Path(p).exists() else 'missing: CPU fallback'}")
    from .llm import settings as llm_settings
    ls = llm_settings()
    b = ls["backend"]
    row(b != "openai" or ls["model"], f"llm {b} model", ls["model"] or "llm.model not set")
    if b == "gemini":
        adc = Path(os.path.expanduser(get("llm.gcp.credentials", "") or ""))
        key = [k for k in ([get("llm.gcp.api_key_env")] if get("llm.gcp.api_key_env") else ["GEMINI_API_KEY", "GOOGLE_API_KEY"]) if os.environ.get(k)]
        row(adc.is_file() or key, "llm.gcp credentials", str(adc) if adc.is_file() else (f"${key[0]}" if key else f"{adc} missing, no API key"))
    elif b == "openai":
        o = ls.get("openai") or {}
        base = o.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ke = o.get("api_key_env") or "OPENAI_API_KEY"
        row(os.environ.get(ke) or "api.openai.com" not in base, "llm.openai key", f"{base} ${ke} {'set' if os.environ.get(ke) else 'not set'}")
    elif b == "api":
        row(os.environ.get("ANTHROPIC_API_KEY"), "llm api key", "$ANTHROPIC_API_KEY")
    elif b == "claude_code":
        from .llm import CLAUDE_BIN_CANDIDATES
        row(any(shutil.which(c) for c in CLAUDE_BIN_CANDIDATES), "llm claude CLI", "claude")
    c = get("container.name", "")
    try:
        r = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=20)
        row(c in r.stdout.split(), f"container {c} running", "docker ps")
    except (OSError, subprocess.TimeoutExpired) as e:
        row(False, f"container {c} running", f"docker: {e}")
    for name, h in get("hosts", {}).items():
        if not ssh:
            row(True, f"hosts.{name}", f"{h.get('ssh')} (not contacted; -s to test ssh)")
            continue
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", h.get("ssh", name), "true"],
                           capture_output=True, text=True)
        row(r.returncode == 0, f"hosts.{name} ssh", h.get("ssh", ""))
    return rows


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m bmkgen.sitecfg")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show")
    c = sub.add_parser("check")
    c.add_argument("-s", "--ssh", action="store_true", help="also test ssh to every host")
    e = sub.add_parser("env")
    e.add_argument("--devbox", default=None, help="host-mode host (default: the first hostenv host)")
    g = sub.add_parser("get")
    g.add_argument("key")
    sh = sub.add_parser("sim-host", help="shell assignments for tools/sim_host_run.sh")
    sh.add_argument("name")
    a = ap.parse_args(argv)
    if a.cmd == "show":
        print(f"# site: {source()}")
        print(json.dumps(get(), indent=2))
    elif a.cmd == "get":
        v = get(a.key)
        print(json.dumps(v) if isinstance(v, (dict, list)) else ("" if v is None else v))
    elif a.cmd == "sim-host":
        try:
            vals = sim_host_shell(a.name)
        except KeyError as e:
            print(f"echo {shlex.quote('[site] ' + str(e.args[0]))} >&2; exit 2")
            return 2
        for k, v in vals.items():
            print(f"{k}={shlex.quote(v)}")
    elif a.cmd == "env":
        for k, v in shell_env(a.devbox).items():
            print(f"export {k}={shlex.quote(v)}")
    else:
        print(f"# site: {source()}")
        rows = check(a.ssh)
        for ok, what, detail in rows:
            print(f"{'ok  ' if ok else 'FAIL'} {what:34s} {detail}")
        return 0 if all(r[0] for r in rows) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
