# Working in this repository

## Read the playbook before designing a benchmark

`bmkgen/playbook.py` holds what building these benchmarks has already taught us, each rule with the run that
produced it. Read it before laying out a new task, choosing an asset, or debugging a failure:

```bash
bmkgen playbook --family hinge      # a family's rules plus the general ones
bmkgen playbook                     # everything
```

The agents that run during a build (the planning agent, the s5 layout doctor, the repair doctor) are given the
rules for the task's family automatically, and the two rules with no downside are template defaults. A person
reading the repository is the gap this file closes.

Add a rule only together with the run that showed it. A rule nobody measured is a guess that will outlive the
person who guessed it; those belong in a comment.

## Answer with geometry before simulating

A simulation round costs about ten minutes, the checks cost seconds, and on 12-10/11 three dead ends (a door
with no pull bar, a cavity too low for any hand, a layout no stance could work) each cost several rounds and
each is a one-line answer from a check:

```bash
bmkgen door-check <asset.usd> --item-h <m> --item-w <m>   # can this container be opened and loaded at all
bmkgen layout-check <project>                             # which arm, how far the door opens, what is in reach
bmkgen probe colliders|reach|chain|stats <...>            # the evidence behind those answers
bmkgen hinge-plan <project>                               # agent-proposed designs, scored by the checks
```

## Sweep what is enumerable; never rule it or guess it

Arm, opening angle, stance: few values, a cheap test each. A rule written from one asset was wrong on the next
one, and the scan settles it in seconds. Agents are for reading across geometry, physics and a failure, and for
saying what to change next - not for picking a value a loop can pick.

## Ship the code you ran

A simulation batch snapshots git HEAD. Uncommitted work does not reach the host unless it is passed as patches
(`BMKGEN_SNAPSHOT_PATCHES=<dir of *.patch>`), so commit first or regenerate the patches after every edit.
