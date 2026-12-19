"""The tests run against a fixed, anonymised lab site (fixtures/site_lab.yaml: a workstation, a cloud host and two
devboxes), not the machine's own site file, so host / path expectations are the same everywhere."""
import os
from pathlib import Path

os.environ["BMKGEN_SITE"] = str(Path(__file__).resolve().parent / "fixtures" / "site_lab.yaml")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _site_per_test():
    """a test that changed HOME / BMKGEN_SITE and reloaded leaves the cache on its site: start each test on the lab site"""
    from bmkgen import sitecfg
    sitecfg.reload()
    yield
