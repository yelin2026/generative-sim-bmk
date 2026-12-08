"""s5 runs its plan checks on layout.ik_backend (default cpu) unless env BMKGEN_IK is set, and restores the backend"""
from types import SimpleNamespace

from bmkgen import kin_fast
from bmkgen.stages import s5_layout as S5


def _ctx(layout=None):
    return SimpleNamespace(p=SimpleNamespace(raw={"layout": layout or {}}))


def test_default_cpu_then_restored(monkeypatch):
    monkeypatch.delenv("BMKGEN_IK", raising=False)
    kin_fast.set_backend("numpy")
    seen = []
    monkeypatch.setattr(S5, "_run", lambda ctx: seen.append(kin_fast.backend()) or {"ok": 1})
    assert S5.run(_ctx()) == {"ok": 1}
    assert seen == ["cpu"] and kin_fast.backend() == "numpy"
    assert S5.PLAN_DEFAULTS["feas_prior"] is True


def test_project_and_env_override(monkeypatch):
    kin_fast.set_backend("numpy")
    seen = []
    monkeypatch.setattr(S5, "_run", lambda ctx: seen.append(kin_fast.backend()))
    monkeypatch.delenv("BMKGEN_IK", raising=False)
    S5.run(_ctx({"ik_backend": "numpy"}))
    monkeypatch.setenv("BMKGEN_IK", "numpy")
    S5.run(_ctx())                                   # env wins: s5 leaves the backend alone
    assert seen == ["numpy", "numpy"] and kin_fast.backend() == "numpy"


def test_restored_on_error(monkeypatch):
    monkeypatch.delenv("BMKGEN_IK", raising=False)
    kin_fast.set_backend("numpy")

    def boom(ctx):
        raise RuntimeError("x")
    monkeypatch.setattr(S5, "_run", boom)
    try:
        S5.run(_ctx())
    except RuntimeError:
        pass
    assert kin_fast.backend() == "numpy"
