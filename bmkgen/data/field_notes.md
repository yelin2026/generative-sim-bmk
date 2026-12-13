# Field notes

Measured lessons from real BMK runs, appended to the layout doctor's and the exec doctor's prompts.

Rules for this file: every entry carries a date and a number that was measured, not estimated. An entry
that turns out to be checkable in code belongs in a gate instead (bmkgen/asset_fit.py, tools/pour_check.py,
tools/cloth_fold_check.py, bmkgen/mechanism.py) — a prose lesson costs a round trip every time, a gate
costs nothing. Delete an entry when its gate lands.

## Cloth folding (card cloth_fold)

- **A released corner does not always stay.** 12-13, G2, pants 0.38 x 0.21 m: the waist corner held at
  0.035 m but the cuff sprang back to 0.091 m by t = 60 s. The fold primitive lifts, arcs over and
  releases; it has no press-before-release step, so anything with stored bending energy reopens.
  Before proposing a fold on a new garment, run `tools/cloth_fold_check.py` (headless FEM, minutes).
- **Only one rectangular sheet satisfies that assumption.** A shape with its own grid builder
  (`cloth.pants_grid`: two legs joined at the crotch) has a free span that the fold primitive does not
  control. That is a new mechanism, not a third layout — `bmkgen.mechanism.classify` refuses it.
- **More overshoot is not the fix.** 12-13: `cloth_fold_over_m` 0.035 was not enough and the s5-feasible
  values were all 0.01, which is the value known not to hold the fold. Overshoot trades reach against
  hold; when both ends fail, the primitive is wrong.
- **Reach, not placement, is what rejects a fold layout.** dt_pants s5 rejections: `plan:ik` 1360
  (`cloth fold: left hand cannot reach [x, y, 1.02] top-down`), `sample: no spot` 1231. On a 0.766 m
  table the far corner of a 0.38 m sheet is outside the top-down envelope of the far arm.

## Layout yield (every family)

- **Read the draw count, not the accepted count.** 12-13, same scene, same robot, three BMKs:
  towel accepted 3 of 6 draws, cloth_in 3 of 4, pants 3 of 3000. All three summaries say "accepted 3".
  A yield under 2 % means the zone rule does not describe where the task is feasible; whatever the
  sweep then finds is a corner, not a region, and the first unseen layout falls outside it.
- **Same cause on every failing layout is the primitive, not the layout.** dt_pants 12-13: L0 passed,
  L1 and L2 both failed `timeout | first_fail:done, goal_never_met, not_folded`. Sampling more layouts
  cannot fix that. A layout that disagrees with its own repeats is the opposite finding — flaky
  reference, raise repeats (dfm2 went 1/3 on one layout, 12-12).

## Knob sweeps (s5_doctor --sweep)

- **The LLM picks the knobs well and the values badly.** 12-13 pants: the doctor named
  `cloth_fold_over_m` and `cloth_fold_fwd`, which were the right two; its values gave 0 feasible of 400
  draws. A 13-point deterministic sweep took 67 s and found 4 feasible combinations. Ask the model
  which knobs, ask the simulator which values.
- **The sweep optimises s5 feasibility only.** Its top rows for pants used `over_m` 0.01, the value that
  does not hold the fold. Feasibility and completion quality are different objectives: never ship the
  sweep's best row without the family's own quality gate.
- **Never thin a grid by an even stride.** 144 combinations strided down to 12 froze two of four axes at
  a single value, because the product's fast axes have periods that divide any round stride. Use
  `random.Random(0).sample` — deterministic and it varies every axis.

## Null policies (s9)

- `flail` has to run in the simulator; `stand_still` and `declare_done` are judged offline from the s7
  hold frames (`oracle.offline_nulls`).
- **Cap the null episodes at the t_max the BMK will ship with.** 12-13 dt_cloth_in: `flail` ran its full
  7201 steps (a 240 s card) against a calibrated t_max of 50 s. Null phases measured 366 s, 415 s and
  1546 s on the same BMK. `oracle.null_tmax_from_oracle` scales them to the calibrated value.

## Acceptance pitfalls

- **`--keep-passed` can skip s9 entirely.** When every BMK layout passed before and the sim version is
  unchanged, select logs `no s9 rerun`. 12-13: an A/B whose only variable was s9 behaviour ran its
  second arm in 36 s and measured nothing. Any s9 experiment needs `--no-keep-passed`.
- **Two acceptances on one out dir produce contradictory verdicts.** 12-13: two runs 12 s apart gave
  opposite s8 results for the same layout. A launcher's `|| exit 1` does not catch the first one,
  because a remote s5 that fails falls back to local and still exits 0.
- **Sync the asset mirror before a remote stage.** An edited scene makes s5 abort with
  `inputs differ from the workstation`, but only after shipping 4.9 MB, which took 233 s on the
  workstation-to-devbox link.
- **`tools/sim_host_run.sh` decides what to sync from a `run <project>` pair in its arguments** and
  refuses without one. To run any other script on a sim host, end the arguments with
  `run <out>/project.used.json` and have the script ignore the trailing pair.

## Scenes and assets

- **A tabletop with many edges renders radiating stripes.** USD's default `catmullClark` subdivision on
  a 206-gon table top: fix with `uniform token subdivisionScheme = "none"` beside each
  `physics:approximation`. 12-13, bare_s03.

## Running experiments

- **`pgrep -f <pattern>` in a waiting shell matches the waiter itself** and deadlocks forever. 12-13 it
  blocked a queued run for two hours. Split the literal (`W="pants_go""8.sh"`) or wait on a pid.
