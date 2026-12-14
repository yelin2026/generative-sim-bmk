"""2026-12-13: a container an author binds is measured for its cavity whatever its category. sr33's FINE-1 organizer
(category "box"), FINE-3 paper cup ("cup") and FINE-2 battery holder ("other") are all outside the eight-category
CONTAINERS list, so they came through with container_inner None and place_in aimed at the top of the bounding box."""
import types

from bmkgen.stages import s1_annotate as S


def _ctx(tasks):
    return types.SimpleNamespace(p=types.SimpleNamespace(raw={"tasks": tasks}))


def test_container_and_stand_are_both_read():
    ctx = _ctx({"capability": [
        {"id": "fine1", "bind": {"objs": ["marker"], "container": "organizer", "stand": "pen_stand"}},
        {"id": "grs1", "bind": {"obj": "milk"}},
    ]})
    assert S.bound_containers(ctx) == {"organizer", "pen_stand"}


def test_every_task_group_is_read():
    ctx = _ctx({"templates": [], "capability": [{"bind": {"container": "cup_a"}}],
                "list": [{"bind": {"c1": "cup_b", "c2": "cup_c"}}]})
    assert S.bound_containers(ctx) == {"cup_a", "cup_b", "cup_c"}


def test_the_item_itself_is_not_a_container():
    ctx = _ctx({"capability": [{"bind": {"objs": ["pen"], "obj": "pen", "container": "cup"}}]})
    assert S.bound_containers(ctx) == {"cup"}


def test_a_project_without_tasks_asks_for_nothing():
    assert S.bound_containers(_ctx({})) == set()
    assert S.bound_containers(types.SimpleNamespace(p=types.SimpleNamespace(raw={}))) == set()


def test_a_binding_that_is_not_a_name_is_ignored():
    ctx = _ctx({"capability": [{"bind": {"container": ["a", "b"], "stand": None}}]})
    assert S.bound_containers(ctx) == set()


def test_a_template_name_list_is_not_a_task_list():
    """tasks.templates holds template names (strings); reading them as specs made s1_annotate error out"""
    ctx = _ctx({"templates": ["pick_lift", "place_in"], "capability": [{"bind": {"container": "cup"}}]})
    assert S.bound_containers(ctx) == {"cup"}
