# Field notes for the doctors

Measured on real BMK runs, with the number that was measured and where. They are given to the layout doctor
(bmkgen/s5_doctor.py) and the execution doctor (bmkgen/exec_doctor.py) so an agent does not rediscover them a
sim round at a time. Every line is a measurement, not a guess; where something turned out not to predict
anything, that is said too. Add to this file when a run teaches something; do not add advice without a number.

## [general] what the agent should not spend a round on
- A geometry verdict is not a parameter problem. When nest_gate / cloth_gate have measured why the judge cannot
  pass, no knob in the catalogue moves it: say give_up and name the asset or the layout. 12-11 four sim rounds
  (about 30 minutes of a GPU) went on lift height and grip force while the real cause was 1.5 mm of clearance.
- Before proposing anything that costs a sim round, the deterministic checks cost about a second:
  `bmkgen.cli preflight <project>` reads the colliders, and `bmkgen.cli fit <project> --set path=v1,v2` searches
  scales, assets and positions against the preflight (and with --s5 against the layout stage).

## [grasp] AgiBot G2, 90-degree parallel gripper
- The jaws open 7.0 cm and 1 cm of that is margin, so a body grasp needs an outer diameter of 6.0 cm or less.
  Anything wider has to be a rim pinch, whatever the project file asks for.
- A rim pinch needs a wall of at least 5 mm, and the wall does not predict whether the pinch holds: walls of
  4.0, 7.4 and 11.4 mm slipped while 5.7 and 8.0 mm held. Only s1b decides. Since 12-12 it tries three sectors
  of the rim rather than the one that scored best, so "it failed" now means the rim, not the sector.
- Under about 20 g the jaws push the object away instead of closing on it; under 150 g a rim pinch tends to
  shove it. A tapered rim slides under the outer finger whatever the depth: 12-12 a plant pot moved 17 mm on
  all three sectors while the hold itself was perfect (2 mm sag, 1.5 deg). That is physics.grasp_push_mm, not
  a grip force problem.
- The smallest thing taken off a table so far is 5.5 x 3.2 cm, and it is picked up on every run.

## [nest_in] stacking bowls
- A nested pair needs about 1 cm of radial clearance (bind.min_gap_m). 1.5 mm looks right in the replay and
  fails the judge; 2 mm of IK slack does not make up for it.
- Scaling one model down a ladder is the reliable way to get three sizes: only 7 BEHAVIOR models have a ladder
  that clears 1 cm at every step. Across models there are 27 three-deep chains in the library, and the
  robowild pet bowl (27.1 cm) is the only container wide enough to be the bottom of one.
- Mixed chains need the middle bowl under about 15 cm or the fixed tabletop positions overlap, and a taller
  middle (8.2 cm against 5.0) can fail the stance clearance check where the shorter one passes.
- A handled bowl's origin is not on its bore axis; place by the AABB centre the judge reads.

## [posture] the human-posture filter (bmkgen/posture.py)
- Read the criterion, not the count: since 12-12 the rejection names it (elbow_flip, comfort, behind, cross,
  over_head) with its margin. "2 rows, comfort by 10 deg" and "419 rows, elbow_flip by 9.9 cm" are different
  problems that used to read the same.
- A tall container is the usual cause of elbow_flip: a 23.9 cm plant pot against bowls of 5-12 cm flipped the
  elbow up-and-inward on 256 IK rows. Swapping it for a bowl fixed it; no knob did.
- Switching the filter off is usually not the fix. On 12-12 both ST-2 layouts still failed, on plain IK in
  transit, with it off.

## [reach] G2 top-down at a table (bmkgen/data/reach_topdown.json)
- Leaning the waist further does not reach further. At a 0.75 m table the arm reaches 0.78 m ahead at waist
  -0.30, 0.70 m at -0.45 and 0.63 m at -0.60.
- The right arm reaches almost nothing at lat +0.10; the usable lateral band is about -0.40 to +0.05.

## [dfm_cloth] towels (bmkgen/cloth.py)
- fold: the far pinch sits half the towel's across-dimension beyond its centre, so the centre has to stay that
  much inside the reach band. sr33's DFM-2 drew 1500 layouts and kept none for want of this; the cap is
  layout.cloth_fwd_max and the preflight prints the value to use.
- cover: the towel's short side has to be at least 1.3x the opening (the two accepted BMKs sit at 1.50 and
  1.57) or the drape cannot keep the 70 % the judge counts.
- in: the opening has to be at least 0.5x the towel's short side and 0.4x its long side (DFM-1 is 17.0 cm over
  a 24 cm side) or the towel drapes over the rim.
- Node spacing must be 2 cm or finer: genie pins the nodes inside a 3 cm sphere, and a corner grasp needs more
  than one or two of them.
