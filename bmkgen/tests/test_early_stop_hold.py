"""the early-stop decision: a settled hold may be fast-forwarded, a moving one never (12-12)"""
from bmkgen.sim_launch import may_stop

G, M = 1.0, 15.0


def test_waits_for_the_idle_signal_and_the_grace():
    assert may_stop(False, True, 50.0, None, G, M) is False
    assert may_stop(False, True, 50.5, 50.0, G, M) is False
    assert may_stop(False, True, 51.0, 50.0, G, M) is True


def test_a_moving_scene_is_cut_only_at_the_cap():
    assert may_stop(False, False, 55.0, 50.0, G, M) is False
    assert may_stop(False, False, 65.0, 50.0, G, M) is True
    assert may_stop(False, False, 65.0, 50.0, G, 0.0) is False       # cap off: never


def test_a_hold_window_follows_the_scene_not_the_cap():
    assert may_stop(True, True, 51.0, 50.0, G, M) is True            # settled: the extension is what it would have seen
    assert may_stop(True, False, 65.0, 50.0, G, M) is False          # still moving: never, cap or no cap
    assert may_stop(True, False, 999.0, 50.0, G, M) is False


def test_the_switch_restores_the_old_behaviour():
    assert may_stop(True, True, 51.0, 50.0, G, M, False) is False    # a hold was never fast-forwarded before 12-12
    assert may_stop(False, True, 51.0, 50.0, G, M, False) is True    # and nothing else changes
