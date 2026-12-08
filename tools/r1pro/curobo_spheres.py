"""cuRobo collision spheres of the R1 Pro links -> bmkgen/data/r1pro_curobo_spheres.json (read by bmkgen/curobo_env.py),
taken from OmniGibson's R1 Pro cuRobo description (robot/galaxea_r1pro/r1pro/curobo/r1pro_description_curobo_arm.yaml,
same link frames as r1pro_original_mirror.urdf: the joint origins agree). The Galaxea gripper links are left out (the
Wuji hand replaces them: curobo_env.WUJI_SPHERES).
  python3 tools/r1pro/curobo_spheres.py <assets>/robot/galaxea_r1pro/r1pro/curobo/r1pro_description_curobo_arm.yaml
"""
import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("--out", default=os.path.join(ROOT, "bmkgen/data/r1pro_curobo_spheres.json"))
    a = ap.parse_args()
    from bmkgen.curobo_env import R1_COLLISION_LINKS
    k = yaml.safe_load(open(a.yaml))["robot_cfg"]["kinematics"]
    sp = k["collision_spheres"]
    out = {l: [[float(v) for v in s["center"]] + [float(s["radius"])] for s in sp[l] if float(s["radius"]) > 0]
           for l in R1_COLLISION_LINKS if l in sp}
    ig = {l: [x for x in v if x in R1_COLLISION_LINKS] for l, v in (k.get("self_collision_ignore") or {}).items()
          if l in R1_COLLISION_LINKS}
    json.dump({"source": os.path.basename(a.yaml), "_ignore": ig, **out}, open(a.out, "w"), indent=0)
    print({l: len(v) for l, v in out.items()}, "->", a.out)


if __name__ == "__main__":
    main()
