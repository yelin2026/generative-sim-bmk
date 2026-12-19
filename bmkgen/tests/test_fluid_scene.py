"""liquid tasks: the background's own PhysicsScene gets the task's rate and the liquid's iteration cap (12-16 hotel lobby)"""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("pxr")


def test_wrapper_sets_rate_and_iterations(tmp_path):
    from pxr import Sdf, Usd, UsdPhysics
    from bmkgen import fluid, genie_task as GT
    st = Usd.Stage.CreateNew(str(tmp_path / "bg.usda"))
    st.SetDefaultPrim(st.DefinePrim("/World", "Xform"))
    UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
    st.Save()
    assert GT.physics_scenes(str(tmp_path / "bg.usda")) == ["/World/PhysicsScene"]
    ctx = NS(p=NS(path_map=[(str(tmp_path), "/geniesim_assets")]), out=tmp_path / "out", local=str, ctr=str)

    def read(hz):
        GT.write_wrapper(ctx, "t", "bg.usda", [], physics_hz=hz)
        lay = Sdf.Layer.OpenAsAnonymous(str(tmp_path / "out/scenes/t.usda"))
        ps = lay.GetPrimAtPath("/World/PhysicsScene")
        return {a.name: a.default for a in ps.attributes} if ps else None
    assert read(240) == {"physxScene:timeStepsPerSecond": 240, "physxScene:maxPositionIterationCount": fluid.FLUID_MAX_POS_ITERS}
    assert read(None) is None                                        # no liquid: the scene stays as it is
