"""posed receiver (bmkgen/human_pose.py) and the hand-over palm the sampler uses (cap_tasks.handover_palm)"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from bmkgen import cap_tasks, human_pose

MANNEQUIN = Path(os.path.expanduser("~/codes/genie_sim_assets/objects/behavior1k_dec/mannequin/nphsfp/usd/standing.usda"))


def _world(path):
    ctx = SimpleNamespace(p=SimpleNamespace(assets=[{"id": "person", "path": path}]), local=lambda p: p)
    return SimpleNamespace(ctx=ctx)


def test_handover_palm_unposed_person_keeps_the_fixed_point(tmp_path):
    assert cap_tasks.handover_palm(_world(str(tmp_path / "standing.usda")), "person") == (
        cap_tasks.HANDOVER_PALM_FWD_M, 0.0, cap_tasks.HANDOVER_PALM_Z_M)


def test_handover_palm_posed_person_gives_its_palm(tmp_path):
    (tmp_path / human_pose.STAMP).write_text(json.dumps({"version": 1, "palm": [0.33, -0.19, 1.11]}))
    assert cap_tasks.handover_palm(_world(str(tmp_path / "receiving.usda")), "person") == (0.33, -0.19, 1.11)


@pytest.mark.skipif(not MANNEQUIN.exists(), reason="BEHAVIOR mannequin asset not on this machine")
def test_receiving_pose_holds_a_palm_out(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("scipy")
    out = tmp_path / "receiving.usda"
    assert human_pose.ensure(str(out), {"from": str(MANNEQUIN), "kind": "receive", "side": "right"})
    d = human_pose.palm_of(str(out))
    x, y, z = d["palm"]
    assert 0.2 < x < 0.4 and -0.30 < y < -0.08 and 0.9 < z < 1.05      # in front, on the right, below the elbow (G2 reach)
    assert d["normal"][2] > 0.9                                         # palm up
    assert not human_pose.ensure(str(out), {"from": str(MANNEQUIN)})    # current: no rebuild
