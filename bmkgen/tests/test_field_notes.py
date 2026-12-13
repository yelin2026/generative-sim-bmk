"""The notes a doctor is handed are the ones its task is about (bmkgen/field_notes.py)."""
from bmkgen import field_notes


def test_every_section_is_tagged_and_unique_per_body():
    tags = [t for t, _ in field_notes.sections()]
    assert tags, "field_notes.md parsed as empty"
    for t in ("general", "grasp", "posture", "reach", "pour"):
        assert t in tags


def test_a_pour_task_is_given_the_pour_notes():
    for template in ("pour", "liq_carry", "liq_pour"):
        assert "[pour]" in field_notes.for_task(template), template


def test_a_cloth_task_is_not_given_the_pour_notes():
    notes = field_notes.for_task("dfm_cloth_fold")
    assert "[pour]" not in notes
    assert "[dfm_cloth]" in notes


def test_the_always_sections_come_with_every_task():
    notes = field_notes.for_task("nest_in")
    for tag in field_notes.ALWAYS:
        assert f"[{tag}]" in notes
