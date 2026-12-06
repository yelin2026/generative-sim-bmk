"""replay: cloth node recording round trip, follow camera occlusion (no Isaac)"""
import numpy as np

from bmkgen import cloth, fluid
from bmkgen.render_replay import FOLLOW_PLACES, FollowCam, Occluders


def test_cloth_recording_round_trip(tmp_path):
    rec = cloth.ClothRecorder(tmp_path, "/Workspace/towel/mesh", rate_hz=10)
    P = np.random.default_rng(0).uniform(-0.2, 0.2, (300, 3)) + [1.0, 2.0, 0.9]
    for i in range(30):
        rec.add(i * 0.05, P + [0.0, 0.0, 0.01 * i])       # 20 Hz in -> 10 Hz kept
    rec.close()
    head, t, pos = fluid.read_recording(tmp_path, "cloth_nodes")
    assert head["prim"] == "/Workspace/towel/mesh" and head["n"] == 300
    assert len(t) == 15 and abs(t[1] - 0.1) < 1e-6
    assert np.abs(pos[0] - P).max() < 1e-3
    assert np.abs(pos[-1] - (P + [0, 0, 0.28])).max() < 1e-3


def test_fluid_read_recording_default_stem(tmp_path):
    assert fluid.read_recording(tmp_path) is None


def test_occluders_block_eye_inside_and_line_of_sight():
    occ = Occluders([[0.0, 0.0, 0.0]], [[1.0, 1.0, 2.0]])            # a shelf
    assert occ.blocked([0.5, 0.5, 1.0], [5.0, 0.5, 0.85])             # eye inside it
    assert occ.blocked([-1.0, 0.5, 1.0], [5.0, 0.5, 0.85])            # line of sight through it
    assert not occ.blocked([-1.0, 3.0, 1.9], [5.0, 3.0, 0.85])        # clear, beside it
    assert not occ.blocked([-3.0, 0.5, 1.0], [0.5, 0.5, 0.85])        # boxes holding the target do not count
    assert not Occluders([], []).blocked([0, 0, 0], [1, 1, 1])


def test_follow_cam_moves_off_a_blocked_place():
    # robot at the origin facing +x: the default eye (2.3 back, 0.7 to the left, 1.9 up) sits in a shelf there
    back, side, up = FOLLOW_PLACES[0]
    shelf = Occluders([[-back - 0.3, side - 0.3, 0.0]], [[-back + 0.3, side + 0.3, 2.2]])
    cam = FollowCam(shelf)
    eye, target = cam.update(0.0, 0.0, 0.0, 0.1)
    assert not shelf.blocked(eye, target)
    assert cam.place != 0 and cam.switches == 1
    free = FollowCam(Occluders([], []))
    eye0, _ = free.update(0.0, 0.0, 0.0, 0.1)
    assert np.allclose(eye0, [-2.3, 0.7, 1.9])


def test_towel_asset_built_by_code(tmp_path):
    import json
    pytest = __import__("pytest")
    pytest.importorskip("pxr")
    pytest.importorskip("PIL")
    from PIL import Image
    cu, pu = tmp_path / "towel" / "cloth.usda", tmp_path / "towel" / "proxy.usda"
    assert cloth.ensure_asset(str(cu), str(pu))
    assert cu.exists() and pu.exists() and cloth.asset_current(str(cu))
    im = np.asarray(Image.open(tmp_path / "towel" / "towel_diffuse.png"))
    assert im.shape[2] == 3 and im.std() < 30            # one coloured cloth, not a uv atlas on a transparent sheet
    assert np.abs(im.reshape(-1, 3).mean(0) / 255 - np.asarray(cloth.DEFAULTS["color"]) * 0.87).max() < 0.08
    assert not cloth.ensure_asset(str(cu), str(pu))       # current: no rebuild
    (tmp_path / "towel" / cloth.ASSET_STAMP).write_text(json.dumps({"version": 1}))
    assert cloth.ensure_asset(str(cu), str(pu))
