"""Read one ego episode into numpy arrays on a single time axis.

Episode directory (as delivered, 2026-12-05 example 01M86JQFFRG8MJBDT9RQZNMQ3E):
  mcap_file/<ep>_calibration.mcap                  /calibration (egocapture2.CalibrationBundle)
  mcap_file/<ep>_max_slam_max_slam.mcap            /tf (world -> imu_head per frame), /tf_static (imu_head -> cameras),
                                                   /ego/slam/global_base_map_points (sparse map), camera calibrations
  mcap_file/<ep>_maxhands_*.mcap                   /hands/maxHands_wrist_transforms (head-front-left -> wrists),
                                                   /hands/maxHands_scene_update (21 keypoints per hand, same frame)
  mcap_file/<ep>_wholebody_*.mcap                  /wholebody/prediction/joints_3d (SMPL-X 55 joints in imu_head)
  mcap_file/<ep>_{side,top}-{left,right}-camera_image-raw.mcap   compressed video (not needed here)
  object_tracking_info/delivery/manifest.json      objects (mesh, mass), world / camera definition
  object_tracking_info/tracks/<obj>.npz            T_world_object, held_by, evidence_state, ... per frame
  object_tracking_info/delivery/<mesh>.obj|usdz    object meshes (metric)
  object_tracking_info/receipt.json, timeline.json frame bookkeeping

Time axis: the tracks' timestamps_ns (native left-camera frames, 1227 at 30 Hz in the example). Every stream is
matched to it by timestamp (nearest within half a frame); frames a stream lacks are NaN.
World: the SLAM world of max_slam.mcap (Z up, metres; origin = head at the first frame, so the floor is ~1.5 m below).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

# SMPL-X body joint indices used here (first 22 = SMPL body)
SMPLX_FEET = [7, 8, 10, 11]        # left/right ankle, left/right foot
SMPLX_PELVIS = 0


@dataclass
class EgoObject:
    id: str
    name_zh: str
    mesh: str                          # absolute path of the metric mesh (obj preferred, else usd/usdz)
    usd: Optional[str]                 # instance USD(Z) shipped with the delivery
    mass_kg: Optional[float]
    extent_m: Optional[List[float]]
    T_world: np.ndarray                # (N, 4, 4), NaN where unknown
    held_by: np.ndarray                # (N,) uint8, 0 = not held (codes as delivered)
    evidence: np.ndarray               # (N,) str
    confidence: np.ndarray             # (N,) float32


@dataclass
class EgoEpisode:
    episode_id: str
    root: str
    t_ns: np.ndarray                   # (N,) int64 frame times
    T_world_head: np.ndarray           # (N, 4, 4) imu_head in world
    T_head_cam: np.ndarray             # (4, 4) head-front-left in imu_head
    wrist: Dict[str, np.ndarray]       # 'left'/'right' -> (N, 4, 4) wrist in world
    hand_kp: Dict[str, np.ndarray]     # 'left'/'right' -> (N, 21, 3) keypoints in world
    body: np.ndarray                   # (N, 55, 3) whole-body joints in world (NaN if missing)
    map_points: np.ndarray             # (M, 3) sparse SLAM map
    objects: Dict[str, EgoObject]
    calibration: dict = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)   # streams that could not be read (incomplete transfer, ...)

    @property
    def n(self) -> int:
        return len(self.t_ns)

    @property
    def fps(self) -> float:
        return float((self.n - 1) / ((self.t_ns[-1] - self.t_ns[0]) * 1e-9)) if self.n > 1 else 0.0


# ---------------------------------------------------------------- small helpers

def _T(t, q) -> np.ndarray:
    """translation dict/seq + quaternion dict (x, y, z, w) -> 4x4"""
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    M[:3, 3] = [t.x, t.y, t.z]
    return M


def _find(root: Path, pattern: str) -> Optional[Path]:
    hits = sorted(p for p in root.glob(pattern) if not p.name.startswith("."))
    return hits[0] if hits else None


def mcap_complete(path: Path) -> bool:
    """an mcap file ends with the magic; a partly transferred one does not"""
    try:
        with open(path, "rb") as fh:
            fh.seek(-8, 2)
            return fh.read(8) == b"\x89MCAP0\r\n"
    except OSError:
        return False


def _messages(path: Path, topics: List[str]):
    """yield (topic, log_time_ns, decoded) for protobuf / json channels"""
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    dec = DecoderFactory()
    with open(path, "rb") as fh:
        r = make_reader(fh)
        cache = {}
        for sch, ch, msg in r.iter_messages(topics=topics):
            if ch.message_encoding == "json":
                yield ch.topic, msg.log_time, json.loads(msg.data)
                continue
            fn = cache.get(ch.id)
            if fn is None:
                fn = cache[ch.id] = dec.decoder_for(ch.message_encoding, sch)
            yield ch.topic, msg.log_time, fn(msg.data)


def _match(t_axis: np.ndarray, t: np.ndarray) -> np.ndarray:
    """index into t_axis for each t (nearest), -1 when farther than half a frame"""
    if len(t) == 0:
        return np.zeros(0, int)
    half = 0.5 * float(np.median(np.diff(t_axis))) if len(t_axis) > 1 else 1.7e7
    j = np.clip(np.searchsorted(t_axis, t), 1, len(t_axis) - 1)
    j = np.where(np.abs(t_axis[j - 1] - t) <= np.abs(t_axis[j] - t), j - 1, j)
    return np.where(np.abs(t_axis[j] - t) <= half, j, -1)


def _nan44(n: int) -> np.ndarray:
    return np.full((n, 4, 4), np.nan)


# ---------------------------------------------------------------- readers

def _read_slam(path: Path, t_axis: np.ndarray, ep: dict):
    n = len(t_axis)
    T_wh = _nan44(n)
    T_hc = None
    pts = np.zeros((0, 3))
    for topic, lt, m in _messages(path, ["/tf", "/tf_static", "/ego/slam/global_base_map_points"]):
        if topic == "/tf":
            for tr in m.transforms:
                if tr.parent_frame_id == "world" and tr.child_frame_id == "imu_head":
                    ts = tr.timestamp.seconds * 10**9 + tr.timestamp.nanos
                    i = _match(t_axis, np.array([ts]))[0]
                    if i >= 0:
                        T_wh[i] = _T(tr.translation, tr.rotation)
        elif topic == "/tf_static":
            for tr in m.transforms:
                if tr.parent_frame_id == "imu_head" and tr.child_frame_id == "head-front-left":
                    T_hc = _T(tr.translation, tr.rotation)
        else:
            stride = m.point_stride
            raw = np.frombuffer(m.data, dtype=np.uint8).reshape(-1, stride)
            pts = raw[:, :12].copy().view(np.float32).reshape(-1, 3).astype(float)
            if m.pose.orientation.w or m.pose.position.x:   # cloud given in a posed frame
                P = _T(m.pose.position, m.pose.orientation)
                pts = pts @ P[:3, :3].T + P[:3, 3]
    ep.update(T_world_head=T_wh, T_head_cam=T_hc if T_hc is not None else np.eye(4), map_points=pts)


def _read_hands(path: Path, t_axis: np.ndarray, T_world_cam: np.ndarray, ep: dict):
    n = len(t_axis)
    wrist = {"left": _nan44(n), "right": _nan44(n)}
    kp = {"left": np.full((n, 21, 3), np.nan), "right": np.full((n, 21, 3), np.nan)}
    for topic, lt, m in _messages(path, ["/hands/maxHands_wrist_transforms", "/hands/maxHands_scene_update"]):
        if topic == "/hands/maxHands_wrist_transforms":
            for tr in m.transforms:
                side = "left" if tr.child_frame_id.endswith("left_wrist") else "right"
                ts = tr.timestamp.seconds * 10**9 + tr.timestamp.nanos
                i = _match(t_axis, np.array([ts]))[0]
                if i >= 0 and np.isfinite(T_world_cam[i, 0, 0]):
                    wrist[side][i] = T_world_cam[i] @ _T(tr.translation, tr.rotation)
        else:
            for e in m.entities:
                side = "left" if "left" in e.id else "right"
                ts = e.timestamp.seconds * 10**9 + e.timestamp.nanos
                i = _match(t_axis, np.array([ts]))[0]
                if i < 0 or not np.isfinite(T_world_cam[i, 0, 0]) or len(e.spheres) < 21:
                    continue
                p = np.array([[s.pose.position.x, s.pose.position.y, s.pose.position.z] for s in e.spheres[:21]])
                kp[side][i] = p @ T_world_cam[i, :3, :3].T + T_world_cam[i, :3, 3]
    ep.update(wrist=wrist, hand_kp=kp)


def _read_body(path: Path, t_axis: np.ndarray, T_world_head: np.ndarray, ep: dict):
    n = len(t_axis)
    body = np.full((n, 55, 3), np.nan)
    for topic, lt, m in _messages(path, ["/wholebody/prediction/joints_3d"]):
        ts = m.timestamp.seconds * 10**9 + m.timestamp.nanos
        i = _match(t_axis, np.array([ts]))[0]
        if i < 0 or not np.isfinite(T_world_head[i, 0, 0]):
            continue
        p = np.array([[q.position.x, q.position.y, q.position.z] for q in m.poses])[:55]
        if m.frame_id not in ("imu_head", ""):
            raise ValueError(f"wholebody joints in unexpected frame {m.frame_id!r}")
        body[i, :len(p)] = p @ T_world_head[i, :3, :3].T + T_world_head[i, :3, 3]
    ep.update(body=body)


def _read_calibration(path: Path) -> dict:
    from google.protobuf.json_format import MessageToDict
    for topic, lt, m in _messages(path, ["/calibration"]):
        d = MessageToDict(m)
        for c in d.get("cameras", []):
            c.pop("vignetting", None)
        return d
    return {}


def _read_objects(track_dir: Path, t_axis: np.ndarray) -> Dict[str, EgoObject]:
    deliv = track_dir / "delivery"
    man = json.loads((deliv / "manifest.json").read_text()) if (deliv / "manifest.json").is_file() else {"objects": []}
    meta = {o["id"]: o for o in man.get("objects", [])}
    out: Dict[str, EgoObject] = {}
    for f in sorted((track_dir / "tracks").glob("*.npz")):
        oid = f.stem
        d = np.load(f, allow_pickle=False)
        idx = _match(t_axis, d["timestamps_ns"])
        n = len(t_axis)
        T = _nan44(n)
        held = np.zeros(n, np.uint8)
        ev = np.full(n, "unobserved", dtype="<U40")
        conf = np.full(n, -1.0, np.float32)
        ok = idx >= 0
        T[idx[ok]] = d["T_world_object"][ok]
        held[idx[ok]] = d["held_by"][ok]
        ev[idx[ok]] = d["evidence_state"][ok]
        conf[idx[ok]] = d["confidence"][ok]
        m = meta.get(oid, {})
        geo = (m.get("links") or [{}])[0].get("geometry") or [{}]
        mesh = geo[0].get("file")
        mesh_p = deliv / mesh if mesh and (deliv / mesh).is_file() else None
        usd = m.get("usd")
        usd_p = deliv / usd if usd and (deliv / usd).is_file() else None
        mass = (m.get("links") or [{}])[0].get("mass_kg") or {}
        out[oid] = EgoObject(
            id=oid, name_zh=m.get("name_zh", oid), mesh=str(mesh_p or usd_p or ""),
            usd=str(usd_p) if usd_p else None,
            mass_kg=mass.get("value") if isinstance(mass, dict) else mass,
            extent_m=geo[0].get("extent_m"), T_world=T, held_by=held, evidence=ev, confidence=conf)
    return out


def load(root: str) -> EgoEpisode:
    """read the episode directory `root` (see module docstring)"""
    R = Path(root)
    mc, tr = R / "mcap_file", R / "object_tracking_info"
    missing: List[str] = []
    # time axis: object tracks, else the SLAM camera frames
    ot = tr / "object_tracks.npz"
    if ot.is_file():
        t_axis = np.load(ot)["timestamps_ns"].astype(np.int64)
    else:
        trk = sorted((tr / "tracks").glob("*.npz"))
        if not trk:
            raise FileNotFoundError(f"{R}: no object tracks (object_tracking_info/tracks/*.npz)")
        t_axis = np.load(trk[0])["timestamps_ns"].astype(np.int64)
    ep_id = (json.loads((tr / "receipt.json").read_text()).get("episode") if (tr / "receipt.json").is_file()
             else R.name)
    ep: dict = {}
    slam = _find(mc, "*_max_slam*.mcap") or _find(tr / "delivery", "max_slam.mcap")
    if slam is None or not mcap_complete(slam):
        raise FileNotFoundError(f"{R}: max_slam mcap missing or incomplete")
    _read_slam(slam, t_axis, ep)
    T_wc = np.einsum("nij,jk->nik", ep["T_world_head"], ep["T_head_cam"])
    hands = _find(mc, "*_maxhands_*.mcap")
    if hands is not None and mcap_complete(hands):
        _read_hands(hands, t_axis, T_wc, ep)
    else:
        missing.append("maxhands")
        ep.update(wrist={s: _nan44(len(t_axis)) for s in ("left", "right")},
                  hand_kp={s: np.full((len(t_axis), 21, 3), np.nan) for s in ("left", "right")})
    wb = _find(mc, "*_wholebody_*.mcap")
    if wb is not None and mcap_complete(wb):
        _read_body(wb, t_axis, ep["T_world_head"], ep)
    else:
        missing.append("wholebody")
        ep.update(body=np.full((len(t_axis), 55, 3), np.nan))
    cal = _find(mc, "*_calibration.mcap")
    calib = _read_calibration(cal) if cal is not None and mcap_complete(cal) else {}
    if not calib:
        missing.append("calibration")
    for cam in ("side-left", "side-right", "top-left", "top-right"):
        p = _find(mc, f"*_{cam}-camera_image-raw.mcap")
        if p is None or not mcap_complete(p):
            missing.append(f"{cam}-camera")
    om = _find(tr / "delivery", "*.objrecon.*.mcap")
    if om is None or not mcap_complete(om):
        missing.append("objrecon")
    rd = tr / "replay-data.js"
    if not rd.is_file() or (tr / f".{rd.name}").exists() or any(tr.glob(f".{rd.name}.*")):
        missing.append("replay-data")
    return EgoEpisode(episode_id=ep_id, root=str(R), t_ns=t_axis, objects=_read_objects(tr, t_axis),
                      calibration=calib, missing=missing, **ep)
