# G1 squat grasp cases (12-08, g1-squat-oracle)

The 12-07 squat sub-tests (sub_c1 work table 0.716 m, sub_c2 gondola bottom layer 0.594 m) on today's task USDs:
an override layer puts the item back where those runs had it, and a plan copy stands the robot there squatting.

    $SIM/bin/geniesim-host-env.sh python3 mk_squat_case.py <task usd> <plan json> <obj prim> <x,y,z> <qw,qx,qy,qz> <stance x,y,yaw> <pelvis_z> <out dir>
    bash sqt_episode.sh <out dir> <tag> <port> <ORACLE_ARM_STOP 0|1>     # MODE=grasp oracle episode, GPU 6 of mm-dev8

Cases used (mm-dev8 $SIM/g1squat/cases):
- c1 = g1_grs l1, /World/Objects/Apple, -0.7731,-2.8275,0.7507, -0.29003,0,0,0.95702, stance -0.6035,-2.4311,-91.09, pelvis 0.640
- c2 = g1_cart_grs3 l0, /World/Objects/Cola_9, -0.4330,2.2726,0.6515, -0.41128,0,0,0.91151, stance -0.3435,2.6489,-91.12, pelvis 0.567

sqt_episode.sh reads case.env (TASK, PROJ, STANCE) from the case dir and uses the CPFS code copies
$SIM/codes/mss_squat (evaluate_sim_bmk g1-squat-loco) and $SIM/codes/create_bmk_g1squat (this branch).
