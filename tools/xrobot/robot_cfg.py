"""robot config of tools/xrobot: robots/<name>.json with "end_effectors": {name: {...}} merged over the top level.
The default end effector is cfg["default_end_effector"]; a run picks another one with --ee (e.g. wuji_hand)."""
import json


def load(path: str, ee: str = "") -> dict:
    cfg = json.load(open(path))
    ees = cfg.get("end_effectors") or {}
    name = ee or cfg.get("default_end_effector") or ""
    if ees:
        if name not in ees:
            raise SystemExit(f"{path}: end effector {name!r} not in {sorted(ees)}")
        cfg.update(ees[name])
    cfg["ee_name"] = name
    cfg.setdefault("fingers", {})
    return cfg


def pop_ee(argv: list) -> str:
    """--ee NAME out of a positional argv (plan_xrobot.py)"""
    if "--ee" in argv:
        i = argv.index("--ee")
        name = argv[i + 1]
        del argv[i:i + 2]
        return name
    return ""
