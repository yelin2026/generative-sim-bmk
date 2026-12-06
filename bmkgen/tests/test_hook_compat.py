from bmkgen.hook_compat import latch_held


def test_latch_held():
    h = latch_held(set(), True, ["WaterGlass"], {"WaterGlass"})
    assert latch_held(h, True, ["WaterGlass"], set()) == {"WaterGlass"}
    assert latch_held(h, True, [], set()) == set()
    assert latch_held(h, False, ["WaterGlass"], set()) == set()
    assert latch_held({"a"}, True, ["a"], None) is None
