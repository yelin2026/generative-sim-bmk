"""Ego input: build a BMK from one egocentric recording (head cameras + SLAM + hands + whole body + object tracks).

This package is the second input mode of bmkgen (the first is a project that lists scene + assets directly). It turns
one recorded episode into the same things an asset project provides - scene geometry, object assets, the task the
person performed and its initial layout - so the stages after it (s0 ... s11) run unchanged.

Modules
  reader   episode directory -> EgoEpisode (one time axis: the native left-camera frames; everything in the SLAM world,
           Z up, metres)
  events   per-object grasp / release segments from the tracks (held_by) checked against the wrist positions
  scene    floor height, the support the objects start on, the fixture they end on (e.g. hooks of a cup rack)
  inspect  CLI: data check report (JSON + HTML) for one episode

The mcap readers are optional dependencies (requirements-ego.txt); nothing outside this package imports it.
"""
