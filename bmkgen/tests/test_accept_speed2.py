"""12-08 acceptance speed-ups: oracle scene cloud from the cache, workers start inside the dispatch loop, videos in the
background from select on"""
import sys
from pathlib import Path
from types import SimpleNamespace

from bmkgen import accept as AC
from bmkgen import primitives as PR

TOOLS = Path(PR.__file__).parent.parent / "tools"


def test_oracle_server_uses_scene_cache():
    src = (Path(PR.__file__).parent / "oracle_server.py").read_text()
    assert "PR.SceneCloud.cached(a.scene" in src and "PR.SceneCloud(a.scene)" not in src
    assert 'f"py{sys.version_info[0]}{sys.version_info[1]}"' in src


def test_sim_batch_starts_workers_in_dispatch_loop():
    src = (TOOLS / "sim_batch.py").read_text()
    i_loop = src.index("while not self.stopping:\n                if pending")
    assert "pending = [(k, h) for k, h in quota" in src[:i_loop]
    assert "time.sleep(self.a.stagger if self.a.stagger < 30 else 30)" not in src
    assert "not busy and not pending and not self.idle_workers()" in src


def _acc(tmp_path, **a):
    A = object.__new__(AC.Accept)
    A.a = SimpleNamespace(no_videos=False, videos_failures=False, videos_serial=False, bmk_layouts=5, project="p.yaml",
                          resume=False, **a)
    A.dir, A.out, A.project = tmp_path, tmp_path, "p.yaml"
    A.logs = []
    A.log = A.logs.append
    A.logf = open(tmp_path / "run.log", "w")
    A._video_line = lambda rc: None
    A.status = {"bmk_pick": {"t": ["L0"]}, "steps": {"sim": {"rc": 0}}}
    return A


def test_videos_run_in_background_and_join(tmp_path, monkeypatch):
    A = _acc(tmp_path)
    monkeypatch.setattr(AC, "REPO", tmp_path)
    A._videos_cmd = lambda: ([sys.executable, "-c", "print('rendered 1/1')"], None)
    A.sh = lambda cmd, **kw: (_ for _ in ()).throw(AssertionError("serial run"))
    A._videos_start()
    assert A._vproc is not None
    assert A.videos() == 0
    A.logf.close()
    assert "rendered 1/1" in (tmp_path / "run.log").read_text()


def test_videos_serial_flag_and_failed_sim(tmp_path, monkeypatch):
    for kw, status in (({"videos_serial": True}, {"sim": {"rc": 0}}), ({}, {"sim": {"rc": 3}})):
        A = _acc(tmp_path)
        A.a.videos_serial = kw.get("videos_serial", False)
        A.status["steps"] = status
        A._videos_cmd = lambda: (["true"], None)
        ran = []
        A.sh = lambda cmd, **k: ran.append(cmd) or 0
        A._videos_start()
        assert A._vproc is None
        assert A.videos() == 0 and ran == [["true"]]          # the step runs them itself


def test_videos_skip_message_kept(tmp_path):
    A = _acc(tmp_path)
    A.status["bmk_pick"] = {}
    A._videos_start()
    assert A._vproc is None
    assert A.videos() == 0 and any("skipped" in m for m in A.logs)


# ---------------------------------------------------------------- final sync covers this batch only (12-11)
def test_final_sync_run_dirs_are_this_batch():
    """The final sync is the safety net for a unit whose own sync_back failed, so it needs this batch's run dirs,
    not the whole runs/ tree (LIQ-3: probes 12 min, blanket final sync 21 min over 613 MB)."""
    import importlib.util
    import sys
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("sb_rels", root / "tools" / "sim_batch.py")
    sb = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = ["sim_batch.py"]
    try:
        spec.loader.exec_module(sb)
    except SystemExit:
        pass
    finally:
        sys.argv = argv
    b = sb.Batch.__new__(sb.Batch)
    b.units = {"a": {"kind": "L", "gtask": "g_l1"}, "b": {"kind": "L", "gtask": "g_l2"},
               "t": {"kind": "T", "gtasks": ["g_l1", "g_t"]}, "n": {"kind": "N", "gtasks": [None]}}
    assert sb.Batch.batch_run_dirs(b) == ["runs/g_l1", "runs/g_l2", "runs/g_t"]
    b.units = {"c": {"kind": "C"}}
    assert sb.Batch.batch_run_dirs(b) == ["runs"]        # nothing to narrow by: the old blanket sync
