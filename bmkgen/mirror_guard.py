"""Never move the shared bmk mirror backwards.

s6 syncs the project's external.bmk_repo into external.bmk_mirror with `rsync --delete` (tools/_env.sh mss_sync).
The mirror is one directory per host, shared by every project and every session on it, while bmk_repo is whatever
checkout the project was created with and stays pinned there. So re-running s6 of an old project replaced the mirror's
code with that old checkout for everyone. 12-14: an 11-30 checkout (dddc49d) went over 12-14 main (501e2a8), deleted
the g2_agent and unitree_g1_loco submodules from the mirror, and broke the contact-report hook tests and every run
that needed the newer hook.

The rule: sync only when the repo's HEAD commit is not older than the one the mirror was last synced from. The stamp
lives in <mirror>/out/, the one directory mss_sync never touches (excluded from its --delete). A mirror without a stamp
(synced by hand, or before this guard) is synced as before, and stamped. Commit time is a proxy: it stops what
happened (an old pinned checkout); two diverged branches of similar age can still overwrite each other.
BMKGEN_MIRROR_DOWNGRADE=1 syncs anyway.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple

STAMP = Path("out") / ".bmkgen_mirror_source.json"


def head(repo) -> Optional[dict]:
    """{repo, head, commit_t} of a git checkout, or None"""
    r = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H %ct"], capture_output=True, text=True)
    if r.returncode or not r.stdout.strip():
        return None
    h, t = r.stdout.split()
    return {"repo": str(repo), "head": h, "commit_t": int(t)}


def _when(t: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))


def may_sync(repo, mirror) -> Tuple[bool, str]:
    """(sync?, why). False only when the repo is provably older than what the mirror holds."""
    if os.environ.get("BMKGEN_MIRROR_DOWNGRADE") == "1":
        return True, "BMKGEN_MIRROR_DOWNGRADE=1"
    cur = head(repo)
    if cur is None:
        return True, f"{repo} has no git head to compare; synced as before"
    try:
        prev = json.loads((Path(mirror) / STAMP).read_text())
        prev_t = int(prev["commit_t"])
    except (OSError, ValueError, KeyError, TypeError):
        return True, "the mirror has no stamp yet"
    if cur["commit_t"] < prev_t:
        return False, (f"bmk_repo {repo} is at {cur['head'][:7]} ({_when(cur['commit_t'])}), older than "
                       f"{str(prev.get('head', '?'))[:7]} ({_when(prev_t)}) that the shared mirror {mirror} was synced "
                       f"from ({prev.get('repo')}). Not syncing: this project runs on the newer mirror. Point "
                       "external.bmk_repo at a current checkout, or set BMKGEN_MIRROR_DOWNGRADE=1 to sync it anyway.")
    return True, ""


def stamp(repo, mirror) -> None:
    """record what the mirror now holds; call after a successful sync"""
    cur = head(repo)
    if cur is None:
        return
    p = Path(mirror) / STAMP
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(cur, synced_t=int(time.time())), indent=1))
