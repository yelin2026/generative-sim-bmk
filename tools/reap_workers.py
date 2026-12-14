#!/usr/bin/env python3
"""Workers whose driver is provably gone - decided by the owner, not by age.

A worker holds its (GPU, slot) flock for its whole life, so one that outlives its driver blocks every later batch
while the GPUs sit empty (12-11: 7 of 8 slots on the 4-GPU devbox held by batches 1-6 days dead, a new batch waited
13 h for a slot). Age alone cannot decide this: a live driver's worker can idle for hours between units, and ending
it costs that batch its slot (12-11: two workers of a running sr33 batch were ended by the age rule).

The owner is recorded already: every batch dir on the sim host holds `owner` = "<hostname>:<driver batch dir>", and
that dir on the driver's machine holds driver.lock, flock'd for the driver's whole life. So the exact question can be
asked here: a driver.lock this process can take means the driver is gone, however young or old the worker is. Only a
batch owned by another machine falls back to the age rule.

    python tools/reap_workers.py <host> [--kill] [--age S] [--json]

Without --kill it only lists. Exit 0; the count of ended workers goes to stdout.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGE_S = 7200.0            # unverifiable batches (another machine's driver): the old age rule


def host_info(host: str) -> dict:
    e = dict(os.environ, BMKGEN_SIMHOST=host)
    r = subprocess.run([str(HERE / "sim_host_run.sh"), "--info"], env=e, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        sys.exit(f"sim_host_run.sh --info failed: {r.stdout}{r.stderr}")
    d = {}
    for ln in r.stdout.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            d[k.strip()] = v.strip().strip("'\"")
    return d


SCAN = r'''
# owners once (one pass over the batch dirs), then the live workers: the nested loop over a network
# filesystem took minutes with a few hundred batches
cd "$SIM/bmkgen/batches" 2>/dev/null && for b in */; do
  n=${b%/}
  printf 'B\t%s\t%s\n' "$n" "$(cat "$n/owner" 2>/dev/null)"
done
cd "$SIM/bmkgen/runs" 2>/dev/null || exit 0
for d in w_*; do
  [ -d "$d" ] || continue
  jp=$(cat "$d/job.pid" 2>/dev/null)
  [ -n "$jp" ] && [ -d "/proc/$jp" ] || continue          # only live worker processes hold a slot
  cur=0; ls "$d"/cur/*.job >/dev/null 2>&1 && cur=1       # a unit is running in it: never a zombie
  slot=$(tr ' ' , < "$d/slot" 2>/dev/null || echo waiting)
  hb="$d/job.pid"; [ -e "$d/driver_hb" ] && hb="$d/driver_hb"     # idle = since the driver last polled, not since start
  age=$(( $(date +%s) - $(stat -c %Y "$hb") ))
  printf 'W\t%s\t%s\t%s\t%s\t%s\n' "$d" "$jp" "$cur" "$slot" "$age"
done
'''


def driver_gone(owner: str, me: str) -> tuple[bool, str]:
    """(the driver of this batch is gone, why). Unknown owner / another machine -> (False, reason)."""
    if not owner or ":" not in owner:
        return False, "no owner recorded"
    host, _, d = owner.partition(":")
    if host != me:
        return False, f"owned by {host}"
    p = Path(d)
    if not p.is_dir():
        return True, "batch dir gone"
    lk = p / "driver.lock"
    if not lk.exists():
        return True, "no driver.lock"
    try:
        f = open(lk, "a+")
    except OSError as e:
        return False, f"driver.lock unreadable ({e})"
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False, "driver alive"
    finally:
        try:
            f.close()
        except OSError:
            pass
    return True, "driver.lock free"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("host", help="site host name, e.g. gpu4 / gpu8b")
    ap.add_argument("--kill", action="store_true", help="end the zombies (default: list only)")
    ap.add_argument("--age", type=float, default=AGE_S, help="fallback age for a batch owned by another machine")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    info = host_info(a.host)
    tgt, sim = info.get("P"), info.get("SIM")
    if not tgt or not sim:
        sys.exit(f"host {a.host}: no ssh target / SIM in --info")
    me = os.uname().nodename
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", tgt, f"SIM={sim} bash -s"], input=SCAN,
                       capture_output=True, text=True, timeout=600)
    owners = {}
    for ln in r.stdout.splitlines():
        f = ln.split("\t")
        if f[:1] == ["B"] and len(f) >= 3:
            owners[f[1]] = f[2]
    rows, zombies = [], []
    for ln in r.stdout.splitlines():
        f = ln.split("\t")
        if f[:1] != ["W"] or len(f) < 6:
            continue
        _, d, jp, cur, slot, age = f[:6]
        bid = next((n for n in owners if d.startswith(f"w_{n}_")), "")
        owner = owners.get(bid, "")
        row = {"worker": d, "pid": jp, "busy": cur == "1", "slot": slot, "age_s": int(age), "batch": bid,
               "owner": owner}
        gone, why = driver_gone(owner, me)
        if not gone and not owner.startswith(me + ":") and int(age) >= a.age:
            gone, why = True, f"{why}, idle {int(age)} s >= {int(a.age)} s"
        row["verdict"] = why
        row["zombie"] = bool(gone and not row["busy"])
        rows.append(row)
        if row["zombie"]:
            zombies.append(row)
    if a.json:
        print(json.dumps(rows, indent=1))
    else:
        for row in rows:
            mark = "ZOMBIE" if row["zombie"] else ("busy" if row["busy"] else "keep")
            print(f"{mark:7s} {row['worker']} pid {row['pid']} slot {row['slot']} age {row['age_s']}s  {row['verdict']}")
    if a.kill and zombies:
        # a worker can take a unit between the scan and now: look again, and leave any that did
        ids = " ".join(z["worker"] for z in zombies)
        r2 = subprocess.run(["ssh", "-o", "BatchMode=yes", tgt,
                             f"for d in {ids}; do ls {sim}/bmkgen/runs/$d/cur/*.job >/dev/null 2>&1 || echo $d; done"],
                            capture_output=True, text=True, timeout=600)
        idle = set(r2.stdout.split())
        zombies = [z for z in zombies if z["worker"] in idle]
    if a.kill and zombies:
        # sim_host_run.sh --stop is the one safe kill: it checks the pid is this run's job.sh (cmdline + cwd, so a
        # reused pid is never hit), stops the ctr container's whole pid namespace (the container init ignores
        # SIGTERM and is not a child of job.sh) and then job.sh's own process group. pkill -P <job.sh> left the
        # container running on ctr hosts while freeing its slot lock (12-14 review)
        e = dict(os.environ, BMKGEN_SIMHOST=a.host)
        subprocess.run([str(HERE / "sim_host_run.sh"), "--stop", *[z["worker"] for z in zombies]], env=e,
                       capture_output=True, text=True, timeout=900)
        print(f"ended {len(zombies)} worker(s) on {a.host}: {', '.join(z['worker'] for z in zombies)}")
    elif zombies:
        print(f"{len(zombies)} zombie worker(s) on {a.host} (run with --kill to end them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
