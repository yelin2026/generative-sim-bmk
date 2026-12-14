"""s5 verify refill: sample by the genie pass rate (verify_refill_want); the target and the stats survive remote
sampling (s5_remote replaces the task state with the one that comes back)"""
import numpy as np

from bmkgen import rules
from bmkgen.stages import s5_layout as S5


class _W:
    def __init__(self, **cfg):
        self.cfg = cfg


def test_refill_by_pass_rate(monkeypatch):
    monkeypatch.setattr(rules, "LAYOUTS_PER_TASK", 1)
    st = {"acc": [], "vstat": [0, 2]}                     # cloth-like: 0 of 2 verified so far
    states = {"a": st, "b": {"acc": ["x"], "vstat": [3, 3]}}
    assert S5.verify_refill_want(_W(), states, st) == 4   # pooled prior 4/7, rate (0 + 8/7) / 4 -> ceil(3.5)
    st["vstat"] = [0, 10]
    assert S5.verify_refill_want(_W(), states, st) == 7   # rate floor 0.15 -> ceil(1 / 0.15)
    assert S5.verify_refill_want(_W(verify_batch=3), states, st) == 3
    assert S5.verify_refill_want(_W(verify_batch=0), states, st) == 1   # the refill before 12-14
    st["acc"] = ["y"]
    assert S5.verify_refill_want(_W(), states, st) == 1   # nothing missing


def test_remote_state_carries_want():
    from bmkgen import s5_remote
    from bmkgen.schema import TaskSpec
    t = TaskSpec(task_id="t", template="pick_place", name_zh="t", instructions_zh=["x"], instructions_en=["x"],
                 bindings={}, skills=[], capabilities=[], t_max_s=60.0)
    st = {"task": t, "acc": [], "rej": {}, "tries": 3, "done": False, "rng": np.random.default_rng(1),
          "want": 5, "vstat": [1, 4]}
    d = s5_remote.decode_state(s5_remote.encode_states({"t": st}, ["t"])["t"])
    assert d["want"] == 5 and d["vstat"] == [1, 4]
