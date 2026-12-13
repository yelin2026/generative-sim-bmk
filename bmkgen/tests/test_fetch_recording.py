"""the recordings stay on the sim host: exec_doctor fetches one when it needs it (12-12)"""
from bmkgen.exec_doctor import fetch_recording


def hook_dir(tmp_path):
    h = tmp_path / "runs" / "task" / "stamp" / "hook" / "ep"
    h.mkdir(parents=True)
    return h


def test_a_recording_that_is_here_is_used_as_is(tmp_path):
    h = hook_dir(tmp_path)
    (h / "fluid_particles.bin").write_bytes(b"xy")
    assert fetch_recording(h, "fluid_particles") == h / "fluid_particles.bin"


def test_without_the_note_there_is_nothing_to_fetch(tmp_path):
    assert fetch_recording(hook_dir(tmp_path), "fluid_particles") is None


def test_an_empty_note_is_not_a_target(tmp_path):
    h = hook_dir(tmp_path)
    (h.parent.parent / "SIM_LOCATION").write_text("full run dir (states.jsonl): \n")
    assert fetch_recording(h, "fluid_particles") is None


def test_a_failed_copy_is_not_an_error(tmp_path):
    h = hook_dir(tmp_path)
    (h.parent.parent / "SIM_LOCATION").write_text("full run dir: nosuchhost.invalid:/nowhere/stamp\n")
    assert fetch_recording(h, "fluid_particles") is None
