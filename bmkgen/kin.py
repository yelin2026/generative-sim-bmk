"""Generic serial-chain kinematics read from a robot USD (or URDF): FK, damped-least-squares IK with a
waist-yaw search, reach-map sampling. Generalizes kosmo/g1_kin.py (checked 2-10 mm against PhysX) to any
chain described by an ArmChain of the robot card. Pure numpy + pxr, no simulator.

API (to implement):
    chain = load_chain(usd_path, arm: ArmChain, root_prim) -> Chain
    T = chain.fk(q: dict) -> 4x4
    q, pos_err, rot_err = chain.ik(T_target, q0, w_rot=..., waist_search=rules.WAIST_YAW_SEARCH_DEG)
    grid = reach_map(chain, bounds, step=rules.REACH_GRID_M, approaches=("top", "side")) -> dict of arrays
    best_grasp(chain, obj_pose, grasps: list[Grasp], extra=...) -> (q_keyframes, residuals)
"""
