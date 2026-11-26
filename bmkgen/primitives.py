"""Oracle motion primitives used by s8: goto, grasp, lift, transit, place, place_in, release,
follow_joint, hold, push_to. Each turns the current state + a target into Cartesian keyframes for kin.ik
and an executor step list (base pose, joint targets, finger command, attach/detach).
Rules applied: transit height over remaining neighbours, low transit for the last item, open fingers
before detach, pre-grasp back-off, waist search.
"""
