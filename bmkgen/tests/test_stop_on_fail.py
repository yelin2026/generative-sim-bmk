"""oracle.stop_on_fail: a first-episode failure ends the process, a failure after a success does not.

The second case is flakiness (12-12: dfm2_fold_towel scored 1/3 on one layout in one process); how flaky the
reference solution is decides what happens to the layout, so the remaining episodes are worth their minutes.
"""
import json
from pathlib import Path

from bmkgen.stages.s8_oracle import stop_on_fail_watch


class Ctx:
    def __init__(self):
        self.lines = []

    def log(self, s):
        self.lines.append(s)


def episode(W: Path, k: int, success: bool, end: str = "success"):
    d = W / "hook" / f"{k:03d}_task"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"result": {"success": success, "end_reason": end, "steps_used": 100}}))


def test_first_episode_fails_stops_the_process(tmp_path):
    ctx = Ctx()
    w = stop_on_fail_watch(ctx, {"task_id": "t", "layout": "L0"}, 3)
    assert w(tmp_path) is None
    episode(tmp_path, 1, False, "timeout")
    assert w(tmp_path) == "oracle episode failed"
    assert "skipping the 2 after it" in ctx.lines[-1]


def test_failure_after_a_success_runs_the_rest(tmp_path):
    ctx = Ctx()
    w = stop_on_fail_watch(ctx, {"task_id": "t", "layout": "L0"}, 3)
    episode(tmp_path, 1, True)
    assert w(tmp_path) is None
    episode(tmp_path, 2, False, "timeout")
    assert w(tmp_path) is None                       # flaky: measure it, do not cut the process short
    assert "flaky" in ctx.lines[-1]
    episode(tmp_path, 3, False, "timeout")
    assert w(tmp_path) is None


def test_all_pass_never_stops(tmp_path):
    ctx = Ctx()
    w = stop_on_fail_watch(ctx, {"task_id": "t", "layout": "L0"}, 2)
    episode(tmp_path, 1, True)
    episode(tmp_path, 2, True)
    assert w(tmp_path) is None
    assert ctx.lines == []


def test_a_half_written_result_waits(tmp_path):
    """the file appears before it is complete: wait for the next poll rather than read a failure into it"""
    ctx = Ctx()
    w = stop_on_fail_watch(ctx, {"task_id": "t", "layout": "L0"}, 2)
    d = tmp_path / "hook" / "001_task"
    d.mkdir(parents=True)
    (d / "result.json").write_text('{"result": {"success": fal')
    assert w(tmp_path) is None
    assert ctx.lines == []
    (d / "result.json").write_text(json.dumps({"result": {"success": False, "end_reason": "timeout"}}))
    assert w(tmp_path) == "oracle episode failed"
