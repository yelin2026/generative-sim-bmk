"""Remote._fan_out: one transfer carried by several rsyncs over disjoint slices of the file list.

The link to the cloud hosts is loss-limited, not bandwidth-limited (216 ms, ~1 % loss, cubic at both ends), so
one TCP stream collapses while n of them carry about n times as much. What matters here is that the slices are
disjoint and cover everything, and that a failing slice still fails the transfer.
"""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parents[2] / "tools"
spec = importlib.util.spec_from_file_location("sim_batch_streams", TOOLS / "sim_batch.py")
PB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PB)


def fake(rc_for=None, streams=None):
    """an object with _fan_out bound and _rsync recorded"""
    seen = []

    def _rsync(rels, argv_for, ok=(0,), tries=1, _kind=None):
        seen.append(list(rels))
        return (rc_for or {}).get(tuple(rels), 0)

    o = SimpleNamespace(seen=seen)
    o._rsync = lambda kind, rels, argv_for, ok=(0,), tries=1: _rsync(rels, argv_for, ok, tries)
    o._fan_out = lambda *a, **k: PB.Remote._fan_out(o, *a, **k)
    if streams is not None:
        os.environ["BMKGEN_RSYNC_STREAMS"] = str(streams)
    else:
        os.environ.pop("BMKGEN_RSYNC_STREAMS", None)
    return o


def test_slices_are_disjoint_and_cover_everything():
    o = fake(streams=4)
    rels = [f"f{i}" for i in range(10)]
    assert o._fan_out("back", rels, lambda lst: []) == 0
    assert len(o.seen) == 4
    flat = sorted(x for s in o.seen for x in s)
    assert flat == sorted(rels)                      # nothing sent twice, nothing dropped
    assert all(o.seen)                               # no empty stream


def test_more_streams_than_files_makes_one_per_file():
    o = fake(streams=8)
    assert o._fan_out("back", ["a", "b"], lambda lst: []) == 0
    assert o.seen == [["a"], ["b"]]


def test_one_stream_or_one_file_stays_a_single_rsync():
    o = fake(streams=1)
    o._fan_out("back", ["a", "b", "c"], lambda lst: [])
    assert o.seen == [["a", "b", "c"]]
    o = fake(streams=4)
    o._fan_out("back", ["only"], lambda lst: [])
    assert o.seen == [["only"]]


def test_a_failing_slice_fails_the_transfer():
    o = fake(rc_for={("f1",): 23}, streams=2)
    assert o._fan_out("back", ["f0", "f1"], lambda lst: []) == 23


def test_an_empty_list_is_a_single_call():
    o = fake(streams=4)
    assert o._fan_out("back", [], lambda lst: []) == 0
    assert o.seen == [[]]
