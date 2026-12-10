"""bmkgen/render_replay.py (the parts without Isaac) and bmkgen/videos.py selection"""
import json
import math

from bmkgen import render_replay as R
from bmkgen import videos as V


def _snap(t, q, z=0.05):
    return {"t": t, "robot": {"base_pos": [0, 0, z], "base_quat": [1, 0, 0, 0], "dof_names": ["a", "b", "idx21_arm_l_joint1"],
                              "q": q}, "articulations": {"/W/door": {"q": [t * 0.1]}}, "objects": {}}


def _state(t, x, yaw, arm):
    return {"t": t, "step": int(t * 20), "objects": {"Cola": {"pos": [x, 0, 1], "quat": [1, 0, 0, 0]}},
            "robot": {"base": [x, 0.5, yaw]}, "joints": {"robot.idx21_arm_l_joint1": arm, "Microwave.door": 0.0},
            "grippers": {"left": {"closed": t > 1, "pos": [x, 0, 1]}}}


def _hook(tmp_path, n=61, dt=0.05):
    h = tmp_path / "hook"
    h.mkdir()
    with open(h / "snapshots.jsonl", "w") as f:
        for t in range(4):
            f.write(json.dumps(_snap(float(t), [t, 2 * t, 0.0], z=0.05 + 0.01 * t)) + "\n")
    with open(h / "states.jsonl", "w") as f:
        for i in range(n):
            t = round(i * dt, 2)
            f.write(json.dumps(_state(t, t, 10.0 * t, -t)) + "\n")
    return h


def test_yaw_quat_roundtrip():
    for y in (-170, -32.3, 0, 45, 179):
        assert abs(R.quat_yaw_deg(R.yaw_quat(y)) - y) < 1e-6


def test_frames_interpolate_snapshots_and_take_20hz_values(tmp_path):
    fr = R.read_frames(_hook(tmp_path), period_s=0.5)
    assert [f["t"] for f in fr] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    f = fr[3]                                                     # t = 1.5
    assert math.isclose(f["q"]["a"], 1.5) and math.isclose(f["q"]["b"], 3.0)      # snapshot interpolation
    assert math.isclose(f["q"]["idx21_arm_l_joint1"], -1.5)                       # 20 Hz joint overrides it
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(f["base_pos"][:2], [1.5, 0.5]))   # low-pass keeps ramps
    assert math.isclose(f["base_pos"][2], 0.065)
    assert math.isclose(R.quat_yaw_deg(f["base_quat"]), 15.0)
    assert math.isclose(f["arts"]["/W/door"][0], 0.15)
    assert f["objects"]["Cola"][0] == [1.5, 0, 1] and f["closed"] == {"left": True}


def test_base_lowpass_removes_rocking_keeps_motion():
    # 20 Hz chassis rocking +-0.5 deg on top of a slow turn (sr33 GRS-6 head view shake)
    samples = [(i * 0.05, 0.01 * i, 0.0, 10.0 + 0.2 * i + (0.5 if i % 2 else -0.5)) for i in range(200)]
    frames = [{"t": t, "base_pos": [x, y, 0.1], "yaw": yaw, "base_quat": R.yaw_quat(yaw), "base_from_state": True}
              for t, x, y, yaw in samples]
    assert R.smooth_base(frames, samples, half=0.25) == len(frames)
    mid = frames[20:180]
    steps = [b["yaw"] - a["yaw"] for a, b in zip(mid, mid[1:])]
    assert max(abs(s - 0.2) for s in steps) < 0.05                    # rocking gone, turn rate kept
    assert all(abs(f["yaw"] - (10.0 + 4.0 * f["t"])) < 0.05 for f in mid)   # no lag
    assert all(abs(f["base_pos"][0] - 0.2 * f["t"]) < 1e-6 for f in mid)


def test_frames_cut_after_early_stop(tmp_path):
    fr = R.read_frames(_hook(tmp_path), period_s=0.25, t_end=0.5)
    assert fr[-1]["t"] <= 0.5 + R.HOLD_S and fr[-1]["t"] >= 2.0
    assert R.episode_end({"bmkgen_early_stop": {"t": 12.5}}) == 12.5 and R.episode_end({}) is None


def test_follow_cam_behind_and_above_the_base():
    c = R.FollowCam()
    eye, target = c.update(1.0, 2.0, 90.0, 0.1)                   # facing +y
    assert eye[1] < 2.0 - 2.0 and eye[2] == R.FOLLOW_UP and target[1] > 2.0
    eye2, _ = c.update(1.0, 2.0, -90.0, 0.05)                     # a sudden turn moves the camera only partly
    assert eye2[1] < 2.0


def test_select_one_success_per_task_plus_failures():
    rows = [{"task_id": "t1", "layout": f"L{i}", "ok": i != 2} for i in range(5)] + \
           [{"task_id": "t2", "layout": "L0", "ok": False}]
    sel = V.select(rows)
    assert [(r["task_id"], r["layout"]) for r in sel] == [("t1", "L0"), ("t1", "L2"), ("t2", "L0")]
    assert len(V.select(rows, failures=False)) == 2 and len(V.select(rows, all_=True)) == 6
