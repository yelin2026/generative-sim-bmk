"""s5 verify caps genie's branch search (primitives.SEARCH_CAP, set by reach_check.expand_batch); BMKGEN_VERIFY_CAP=0
leaves the full search"""
from bmkgen import primitives as PR, reach_check


def _seen(monkeypatch, env):
    got = []
    monkeypatch.setattr(PR, "SEARCH_CAP", None)
    monkeypatch.setattr(PR, "expand", lambda plan, log=None: got.append(PR.SEARCH_CAP) or [])
    if env is not None:
        monkeypatch.setenv("BMKGEN_VERIFY_CAP", env)
    reach_check.expand_batch([{"key": "k", "plan": {"steps": []}}], procs=1)
    return got[0]


def test_verify_caps_search(monkeypatch):
    assert _seen(monkeypatch, None)
    assert PR.VERIFY_BLOCK_BRANCHES > 75 and PR.VERIFY_CLOTH_BRANCHES > 14     # the latest successes seen (12-14)


def test_cap_off(monkeypatch):
    assert _seen(monkeypatch, "0") is None
