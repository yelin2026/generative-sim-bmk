"""shared robot-level cache (s3 reach maps, IRM): seed a project copy from it, publish new files into it"""
from bmkgen import shared_cache


def test_fetch_publish(tmp_path, monkeypatch):
    monkeypatch.setenv("BMKGEN_SHARED_CACHE", str(tmp_path / "shared"))
    a = tmp_path / "projA" / "irm_cache" / "irm_x.npz"
    b = tmp_path / "projB" / "irm_cache" / "irm_x.npz"
    assert not shared_cache.fetch(a, "irm")
    a.parent.mkdir(parents=True)
    a.write_bytes(b"map")
    shared_cache.publish(a, "irm")
    assert (tmp_path / "shared" / "irm" / "irm_x.npz").read_bytes() == b"map"
    assert shared_cache.fetch(b, "irm") and b.read_bytes() == b"map"
    assert not shared_cache.fetch(tmp_path / "projB" / "irm_cache" / "irm_y.npz", "irm")
