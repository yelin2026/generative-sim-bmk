"""Machine-wide cache for robot-only artifacts shared by all projects (s3 reach maps, the s5 IRM).

Both are keyed by a content hash of everything they depend on (robot card / URDF / init state / code constants),
so a file with the same name is the same map whatever project built it. Before 2026-11-29 each project kept them
only in its own out dir: a new project on the same G2 rebuilt the reach maps (~3 min) and the IRM (~17 min, 1603
chunks) on the shared workstation CPU (feasibility run, 5 new projects at once: load 160).

Layout: $BMKGEN_SHARED_CACHE/<kind>/<file name> (default ~/.cache/bmkgen/<kind>). The project's own copy stays the
primary location (s5_remote ships <out>/irm_cache to the devbox); this directory only seeds and receives it.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def shared_dir(kind: str) -> Path:
    root = os.environ.get("BMKGEN_SHARED_CACHE") or str(Path.home() / ".cache" / "bmkgen")
    return Path(root) / kind


def fetch(local: Path, kind: str) -> bool:
    """True when `local` exists, after copying it from the shared cache if only that has it"""
    local = Path(local)
    if local.exists():
        return True
    src = shared_dir(kind) / local.name
    if not src.exists():
        return False
    try:
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + f".{os.getpid()}.part")
        shutil.copy2(src, tmp)
        os.replace(tmp, local)
        return True
    except OSError:
        return False


def publish(local: Path, kind: str) -> None:
    """copy a freshly built cache file into the shared cache (best effort, atomic rename)"""
    local = Path(local)
    dst = shared_dir(kind) / local.name
    if dst.exists() or not local.exists():
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".{os.getpid()}.part")
        shutil.copy2(local, tmp)
        os.replace(tmp, dst)
    except OSError:
        pass
