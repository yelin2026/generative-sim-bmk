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
    assert f["base_pos"][:2] == [1.5, 0.5] and math.isclose(f["base_pos"][2], 0.065)
    assert math.isclose(R.quat_yaw_deg(f["base_quat"]), 15.0)
    assert math.isclose(f["arts"]["/W/door"][0], 0.15)
    assert f["objects"]["Cola"][0] == [1.5, 0, 1] and f["closed"] == {"left": True}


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


def test_hook_view_ego_hang_only(tmp_path):
    """the fixed rack close-up comes only from an ego hang background (ego_scene.json with hooks next to it)"""
    import json
    bg = tmp_path / "background.usda"
    assert R.hook_view(str(bg)) is None                                     # genie / kosmo scene: no extra view
    (tmp_path / "ego_scene.json").write_text(json.dumps({"hooks": []}))
    assert R.hook_view(str(bg)) is None                                     # ego carry version: no rods
    hooks = [{"point": [x, -1.45, 1.0], "dir": [0.0, 1.0]} for x in (0.0, 0.12, 0.24)]
    (tmp_path / "ego_scene.json").write_text(json.dumps({"hooks": hooks}))
    v = R.hook_view(str(bg))
    assert v["focal"] == R.HOOK_VIEW_FOCAL
    assert abs(v["target"][0] - 0.12) < 1e-6 and v["target"][2] < 1.0      # rack centre, under the rods (hung cups)
    assert v["eye"][1] > v["target"][1] and v["eye"][2] > v["target"][2]   # on the rod (aisle) side, above
    for rx in (-0.5, 0.7):                                                  # the rack end away from the robot
        v = R.hook_view(str(bg), [rx, -0.9])
        assert (v["eye"][0] - 0.12) * (rx - 0.12) < 0


def test_ego_background_detected(tmp_path):
    """ego scenes (ego_scene.json next to background.usda) get the sharper video settings, other scenes do not"""
    bg = tmp_path / "background.usda"
    assert not R.is_ego_background(str(bg))
    (tmp_path / "ego_scene.json").write_text("{}")
    assert R.is_ego_background(str(bg))
    assert R.EGO_VIDEO["size"][0] >= 1280 and R.EGO_VIDEO["aa"] == 4
