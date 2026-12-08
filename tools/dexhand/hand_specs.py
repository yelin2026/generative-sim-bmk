"""Dexterous hands of the G2 for bmkgen (tools/dexhand): kinematic spec per hand and side.

  urdf      URDF that contains the hand (sharpa: the hand alone, flange first; wuji: genie's whole G2_crsB_wuji robot)
  root      the frame the hand model is expressed in (sharpa: its flange, mounted on arm_*_end_link; wuji: arm_*_end_link)
  free      joints of the pinch synergy (thumb, index, middle)
  extra     ring / pinky held curled (rad); hold_zero: held at 0
  pads      per finger the links whose collision is the pad (pad group = thumb / index / middle)
  prefix    every hand link / joint starts with it
"""
import os

ASSETS = os.path.expanduser("~/codes/genie_sim_assets")
GENIE_CFG = os.path.expanduser("~/codes/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg")


def spec(hand: str, side: str, assets: str = ASSETS, genie_cfg: str = GENIE_CFG) -> dict:
    s = "r" if side.startswith("r") else "l"
    side = "right" if s == "r" else "left"
    if hand == "sharpa":
        P = side + "_"
        return {"hand": hand, "side": side, "s": s, "prefix": P,
                "urdf": f"{assets}/robot/sharpa_wave_01/{side}_sharpa_wave/{side}_sharpa_wave_with_flange.urdf",
                "root": P + "hand_flange",
                "free": [P + n for n in ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
                                         "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
                                         "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP")],
                "extra": {P + "ring_MCP_FE": 1.3, P + "ring_PIP": 1.3, P + "ring_DIP": 0.9,
                          P + "pinky_MCP_FE": 1.3, P + "pinky_PIP": 1.3, P + "pinky_DIP": 0.9, P + "pinky_CMC": 0.0},
                "hold_zero": [P + "ring_MCP_AA", P + "pinky_MCP_AA"],
                "pads": {f: [P + f + "_elastomer", P + f + "_DP"] for f in ("thumb", "index", "middle")},
                "skip_body": ("elastomer", "fingertip", "flange", "wrist")}
    if hand == "wuji":
        P = f"hand_{s}_"
        return {"hand": hand, "side": side, "s": s, "prefix": P,
                "urdf": f"{genie_cfg}/G2_crsB_wuji/G2_crsB_wuji.urdf",
                "root": f"arm_{s}_end_link",
                "free": [P + f"{f}_joint{k}" for f in ("thumb", "index", "middle") for k in (1, 2, 3, 4)],
                "extra": {P + f"{f}_joint{k}": v for f in ("ring", "pinky") for k, v in ((1, 1.3), (3, 1.3), (4, 0.9))},
                "hold_zero": [P + "ring_joint2", P + "pinky_joint2"],
                "pads": {f: [P + f + "_link4"] for f in ("thumb", "index", "middle")},
                "skip_body": ("pad_link",)}
    raise ValueError(f"unknown hand {hand!r}")
