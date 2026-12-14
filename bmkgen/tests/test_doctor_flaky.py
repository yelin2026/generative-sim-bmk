"""the doctor is not sent after a flaky reference solution: there is no patch to find.

s8 reliability says how many episodes of a layout passed. When some did, the same plan on the same scene works
part of the time, so a parameter patch cannot be the fix - and the doctor's search is the most expensive thing
the pipeline does (rounds x candidates x verification episodes).
"""
import json

from bmkgen.exec_doctor import failed_tasks


def summary(d, layout, ok, n_ok, n_ran):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{layout}_summary.json").write_text(json.dumps({
        "ok": ok, "runs": [{"success": i < n_ok} for i in range(n_ran)],
        "reliability": {"ok": n_ok, "ran": n_ran, "of": 3, "flaky": bool(n_ok and n_ok < n_ran)}}))


def test_a_deterministic_failure_is_doctored(tmp_path):
    summary(tmp_path / "artifacts" / "s8_oracle" / "t1", "L0", False, 0, 1)
    flaky = {}
    assert failed_tasks(tmp_path, None, flaky) == {"t1": "L0"}
    assert flaky == {}


def test_a_flaky_failure_is_not_doctored(tmp_path):
    summary(tmp_path / "artifacts" / "s8_oracle" / "t1", "L0", False, 1, 3)
    flaky = {}
    assert failed_tasks(tmp_path, None, flaky) == {}
    assert flaky["t1"]["L0"]["ok"] == 1


def test_one_deterministic_layout_is_enough_to_doctor(tmp_path):
    d = tmp_path / "artifacts" / "s8_oracle" / "t1"
    summary(d, "L0", False, 1, 3)       # flaky
    summary(d, "L1", False, 0, 1)       # never works
    flaky = {}
    assert failed_tasks(tmp_path, None, flaky) == {"t1": "L0"}
    assert flaky == {}


def test_a_passing_task_is_left_alone(tmp_path):
    summary(tmp_path / "artifacts" / "s8_oracle" / "t1", "L0", True, 3, 3)
    flaky = {}
    assert failed_tasks(tmp_path, None, flaky) == {}
    assert flaky == {}
