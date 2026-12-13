"""The measured notes in bmkgen/data/field_notes.md, filtered to what a task is about.

The doctors are given these so an agent does not rediscover a number that a previous run already paid for.
Sections are tagged [general], [grasp], [nest_in], [bridge], [posture], [reach], [dfm_cloth]; a prompt gets [general]
plus the ones its template and its failure touch.
"""
from __future__ import annotations

import os
import re
from typing import Iterable, List

PATH = os.path.join(os.path.dirname(__file__), "data", "field_notes.md")
ALWAYS = ("general", "grasp", "posture", "reach")
ALIAS = {"phy_bridge": ("bridge",), "phy_stack": ("bridge",), "liq_carry": ("pour",), "liq_pour": ("pour",)}


def sections() -> List[tuple]:
    try:
        text = open(PATH).read()
    except OSError:
        return []
    out = []
    for m in re.finditer(r"^## \[(\w+)\][^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S):
        out.append((m.group(1), m.group(0).strip()))
    return out


def for_task(template: str = "", extra: Iterable[str] = ()) -> str:
    """the notes a task of this template should see, as one markdown block ("" when there are none)"""
    want = set(ALWAYS) | set(extra or ())
    t = (template or "").strip()
    if t:
        want.add(t)
        if t.startswith("dfm_cloth"):
            want.add("dfm_cloth")
        # a template whose section is not named after it
        want |= set(ALIAS.get(t, ()))
    keep = [body for tag, body in sections() if tag in want]
    return "\n\n".join(keep)
