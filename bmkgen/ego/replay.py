"""The tracking delivery's replay bundle (object_tracking_info/replay-data.js): dense scene points + per-object data.

Format (2026-12 delivery): `window.registerEpisodeReplay("<episode>", {meta}, ["<base64>", ...]);` - the base64 chunks
joined are ONE gzip stream; meta.arrays[name] = {type: f32|f64|i16|u8|u32, offset (bytes), length (elements)} into
the decompressed buffer. Arrays used here (SLAM world frame, metres, the same frame as max_slam / object_tracks.npz):
  scene_vertices (N*3 f32)  fused stereo scene points (12-05 example: 3.0 M, floor to head height)
  scene_rgb      (N*3 u8)   their colours
  <obj>_poses    (F*16 f32) row-major 4x4 per frame (translation in elements 3, 7, 11), zeros = no pose
  <obj>_valid / _support / _rotation_observed (F u8)
The rest (hand meshes, masks, camera) is for the viewer and is not decoded into named arrays here.
"""
from __future__ import annotations

import base64
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

_DT = {"f32": np.float32, "f64": np.float64, "i16": np.int16, "u8": np.uint8, "u32": np.uint32}


@dataclass
class Replay:
    episode_id: str
    meta: dict                                   # everything but arrays / masks
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def scene_points(self) -> np.ndarray:
        return self.arrays["scene_vertices"].reshape(-1, 3)

    @property
    def scene_rgb(self) -> np.ndarray:
        return self.arrays["scene_rgb"].reshape(-1, 3)

    def poses(self, obj: str) -> Optional[np.ndarray]:
        a = self.arrays.get(f"{obj}_poses")
        return None if a is None else a.reshape(-1, 4, 4)


def find(root: str) -> Optional[Path]:
    p = Path(root)
    for c in (p / "object_tracking_info" / "replay-data.js", p / "replay-data.js"):
        if c.is_file():
            return c
    return None


def complete(path: Path) -> bool:
    """the bundle ends with the closing ');' (a cut copy ends inside a base64 chunk: 12-05 transfer)"""
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 16))
        return f.read().rstrip().endswith(b");")


def load(path, names=None) -> Replay:
    """names: array names to keep (None = all)"""
    path = Path(path)
    s = path.read_text()
    a, b = s.index("("), s.rindex(")")
    ep, meta, chunks = json.loads("[" + s[a + 1:b] + "]")
    buf = gzip.decompress(b"".join(base64.b64decode(c) for c in chunks))
    arrays = {}
    for k, v in meta.get("arrays", {}).items():
        if names is not None and k not in names:
            continue
        arrays[k] = np.frombuffer(buf, _DT[v["type"]], count=int(v["length"]), offset=int(v["offset"])).copy()
    return Replay(episode_id=ep, meta={k: v for k, v in meta.items() if k not in ("arrays", "masks")}, arrays=arrays)
