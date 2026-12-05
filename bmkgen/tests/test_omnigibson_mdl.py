"""bmkgen/omnigibson_mdl.py: OmniGibson MDL modules land next to a BEHAVIOR-1K asset that uses them."""
from bmkgen import omnigibson_mdl


def test_ensure(tmp_path):
    a = tmp_path / "a" / "obj.usda"
    a.parent.mkdir()
    a.write_text("#usda 1.0\ndef Shader \"S\" { uniform asset info:mdl:sourceAsset = @omnigibson_vray_mtl.mdl@ }\n")
    assert omnigibson_mdl.ensure(str(a)) == 3
    assert all((a.parent / f).read_bytes() == (omnigibson_mdl.DATA / f).read_bytes() for f in omnigibson_mdl.MDL)
    assert (a.parent / omnigibson_mdl.LICENSE_NAME).exists()
    assert omnigibson_mdl.ensure(str(a)) == 0              # already there
    b = tmp_path / "b" / "plain.usda"
    b.parent.mkdir()
    b.write_text("#usda 1.0\ndef Xform \"X\" {}\n")
    assert omnigibson_mdl.ensure(str(b)) == 0 and not (b.parent / omnigibson_mdl.MDL[0]).exists()
