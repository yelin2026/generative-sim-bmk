"""12-09 video review fixes: same-name project copies (genie task ownership, replay inputs) and the two-arm gap"""
import json

import numpy as np
import pytest

from bmkgen import genie_task as GT, primitives as PR, render_replay as RR


def test_scene_owner():
    assert GT.scene_owner("bmkgen_out/20261204/nine_frg_g2m/scenes/t_l0.usda") == "bmkgen_out/20261204/nine_frg_g2m"
    assert GT.scene_owner("/geniesim_assets/bmkgen_out/x/p/scenes/a.usda") == "bmkgen_out/x/p"
    assert GT.scene_owner("background/store/background.usda") == ""


def _task(tmp_path, scene):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"scene": {"scene_usd": scene}}))
    return p


def test_check_owner(tmp_path, monkeypatch):
    monkeypatch.delenv("BMKGEN_GENIE_TAKEOVER", raising=False)
    p = _task(tmp_path, "bmkgen_out/20261204/nine_frg_g2m/scenes/t_l0.usda")
    GT.check_owner(p, "bmkgen_out/20261204/nine_frg_g2m/scenes/t_l0.usda")          # same project: fine
    GT.check_owner(tmp_path / "missing.json", "bmkgen_out/a/p/scenes/t.usda")        # new task: fine
    with pytest.raises(RuntimeError, match="same name"):
        GT.check_owner(p, "bmkgen_out/fastpath_test/nine_frg_g2m/scenes/t_l0.usda")
    monkeypatch.setenv("BMKGEN_GENIE_TAKEOVER", "1")
    GT.check_owner(p, "bmkgen_out/fastpath_test/nine_frg_g2m/scenes/t_l0.usda")


def test_foreign_refs(tmp_path):
    sc = tmp_path / "scene.usda"
    sc.write_text('prepend references = @/geniesim_assets/bmkgen_out/fastpath_test/nine_frg_g2m/artifacts/s1b_physics/'
                  'fridge_b/physics.usda@\n@/geniesim_assets/bmkgen_out/20261204/nine_frg_g2m/artifacts/x.usda@\n'
                  '@/geniesim_assets/bmkgen_out/mk_store_g2m/artifacts/s2_scene/y.usda@\n')
    inp = {"background": "/geniesim_assets/bmkgen_out/20261204/nine_frg_g2m/scenes/t.usda", "scene": str(sc)}
    bad = RR.foreign_refs(inp, "/geniesim_assets/bmkgen_out/20261204/nine_frg_g2m")
    assert bad == ["bmkgen_out/fastpath_test/nine_frg_g2m/artifacts/s1b_physics/fridge_b/physics.usda"]
    assert RR.foreign_refs(inp, "/geniesim_assets/bmkgen_out/fastpath_test/nine_frg_g2m") == [
        "bmkgen_out/20261204/nine_frg_g2m/artifacts/x.usda", "bmkgen_out/20261204/nine_frg_g2m/scenes/t.usda"]


class _FakeArm:
    """link points of a straight arm from the shoulder at y0 to the hand at (x, y_hand)"""

    def __init__(self, y0, sl):
        self.y0, self.sl = y0, sl

    def link_points(self, q):
        y_hand = float(np.asarray(q)[self.sl][0])
        return np.array([[0.0, self.y0, 0.3], [0.2, (self.y0 + y_hand) / 2, 0.3], [0.45, y_hand, 0.3]])


def test_arms_gap_crossing():
    arms = {"left": _FakeArm(0.2, slice(0, 7)), "right": _FakeArm(-0.2, slice(7, 14))}
    apart = np.zeros(14); apart[0], apart[7] = 0.25, -0.25
    cross = np.zeros(14); cross[0], cross[7] = -0.15, 0.15          # the hands pass each other: the links intersect
    g, _ = PR.arms_gap(arms, [apart])
    assert g > 0.2
    g, k = PR.arms_gap(arms, [apart, cross, apart])
    assert g < 0 and k == 1
