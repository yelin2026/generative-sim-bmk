"""Judge consistency of episodes run with BMKGEN_FAST_HOOK (bmkgen/sim_speed.py).
  python3 tools/profile/check_fast_hook.py <results.jsonl | run dir> ...      (bmk mirror on sys.path, e.g. geniesim env)
Per episode (run dir of tools/profile/run_episode.py / ab_batch.py):
  - verify episodes: cache hits and mismatches from <hook dir>/bmkgen_fast_hook.json (mismatch = a cached pose / AABB /
    contact path that differs from the original computation; must be 0)
  - every episode: judge_replay re-judges the recorded states.jsonl offline and compares the verdict (success,
    end_reason, failure tags) with the online result.json (early-stopped runs are replayed with the same static
    extension). A frame the fast path got wrong for the judge would show up as an online/offline difference only if
    the online judge saw different frames than were recorded, so this checks the hook's feed; the frame values
    themselves are checked by verify mode.
Prints one line per episode and a total; exit 1 on any mismatch or verdict difference."""
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bmkgen import judge_replay as JR  # noqa: E402


def run_dirs(args):
    for a in args:
        if a.endswith(".jsonl"):
            for ln in open(a):
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("run_dir"):
                        yield r["run_dir"], r.get("config", "")
        else:
            yield a, ""


def contract_of(run_dir):
    sm = Path(run_dir) / "summary.json"
    s = json.loads(sm.read_text()) if sm.exists() else {}
    s = s[0] if isinstance(s, list) else s
    return s


def main():
    bad, n, hits, mism = 0, 0, 0, 0
    for d, cfg in run_dirs(sys.argv[1:]):
        for hd in sorted(glob.glob(os.path.join(d, "hook", "*"))):
            res_f, st_f = Path(hd) / "result.json", Path(hd) / "states.jsonl"
            if not res_f.exists() or not st_f.exists():
                continue
            full = json.loads(res_f.read_text())
            res = full.get("result") or {}
            fh = Path(hd) / "bmkgen_fast_hook.json"
            stats = json.loads(fh.read_text()) if fh.exists() else {}
            m = sum(v[1] for k, v in stats.items() if isinstance(v, list))
            h = sum(v[0] for k, v in stats.items() if isinstance(v, list))
            meta = JR.run_meta(Path(hd))
            contract = meta.get("contract") or os.environ.get("BMK_CONTRACT") or str(Path(d).parents[2] / "contract.yaml")
            stopped = "frames_extended" in (full.get("bmkgen_early_stop") or {})      # sim_launch early stop fired
            rep = JR.replay_run(hd, contract, extend=stopped)
            same = JR.verdict(rep) == JR.verdict(res)
            n += 1
            if stats.get("mode") == "verify":
                hits += h
                mism += m
            bad += (not same) or (m > 0 and stats.get("mode") == "verify")
            print(f"{'OK ' if same and not m else 'BAD'} {cfg:>14} {Path(d).parent.name[-60:]} online={JR.verdict(res)['success']}"
                  f"/{res.get('end_reason')} replay={JR.verdict(rep)['success']}/{rep.get('end_reason')} "
                  f"fast_hook={stats.get('mode', '-')} hits={h} mismatches={m}")
    print(f"{n} episodes, {bad} bad; verify: {hits} cache hits checked, {mism} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
