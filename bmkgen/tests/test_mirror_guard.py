import json
import os
import subprocess

from bmkgen import mirror_guard as MG

OLD, NEW = "2026-11-30T11:17:16+08:00", "2026-12-14T11:31:08+08:00"


def _repo(p, when):
    p.mkdir()
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t", GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    subprocess.run(["git", "init", "-q", str(p)], check=True, env=env)
    (p / "f").write_text("x")
    subprocess.run(["git", "-C", str(p), "add", "f"], check=True, env=env)
    subprocess.run(["git", "-C", str(p), "commit", "-q", "-m", "c"], check=True, env=env)
    return p


def test_an_older_checkout_may_not_overwrite_a_newer_mirror(tmp_path, monkeypatch):
    """12-14: an 11-30 checkout went over 12-14 main and took two submodules with it."""
    monkeypatch.delenv("BMKGEN_MIRROR_DOWNGRADE", raising=False)
    old, new, mirror = _repo(tmp_path / "old", OLD), _repo(tmp_path / "new", NEW), tmp_path / "mirror"
    mirror.mkdir()
    assert MG.may_sync(new, mirror)[0]                 # no stamp yet: as before
    MG.stamp(new, mirror)
    ok, why = MG.may_sync(old, mirror)
    assert not ok and MG.head(old)["head"][:7] in why and MG.head(new)["head"][:7] in why
    assert MG.may_sync(new, mirror)[0]                 # the same age is fine
    monkeypatch.setenv("BMKGEN_MIRROR_DOWNGRADE", "1")
    assert MG.may_sync(old, mirror)[0]


def test_stamp_lives_where_mss_sync_never_deletes(tmp_path):
    new, mirror = _repo(tmp_path / "new", NEW), tmp_path / "mirror"
    MG.stamp(new, mirror)
    st = mirror / "out" / ".bmkgen_mirror_source.json"
    assert json.loads(st.read_text())["head"] == MG.head(new)["head"]


def test_no_git_or_a_broken_stamp_syncs_as_before(tmp_path, monkeypatch):
    monkeypatch.delenv("BMKGEN_MIRROR_DOWNGRADE", raising=False)
    plain, mirror = tmp_path / "plain", tmp_path / "mirror"
    plain.mkdir()
    (mirror / "out").mkdir(parents=True)
    assert MG.head(plain) is None and MG.may_sync(plain, mirror)[0]
    (mirror / "out" / ".bmkgen_mirror_source.json").write_text("{not json")
    assert MG.may_sync(_repo(tmp_path / "old", OLD), mirror)[0]
