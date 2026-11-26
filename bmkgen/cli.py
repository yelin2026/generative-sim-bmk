"""bmkgen command line.

    python -m bmkgen.cli run projects/kosmo_teahouse.yaml            # whole pipeline (skips cached / provided stages)
    python -m bmkgen.cli run P.yaml --only s3_robot --force s3_robot # one stage
    python -m bmkgen.cli run P.yaml --until s5_layout --llm off      # code-only, stop after layouts
    python -m bmkgen.cli status P.yaml                               # stage table + open review items
    python -m bmkgen.cli review P.yaml                               # print the review queue
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bmkgen")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("project")
    r.add_argument("--only", nargs="*")
    r.add_argument("--force", nargs="*")
    r.add_argument("--until")
    r.add_argument("--llm", choices=["on", "off"])
    s = sub.add_parser("status")
    s.add_argument("project")
    v = sub.add_parser("review")
    v.add_argument("project")
    a = ap.parse_args(argv)

    from .pipeline import STAGES, Project, run
    if a.cmd == "run":
        res = run(a.project, only=a.only, force=a.force, until=a.until,
                  llm=None if a.llm is None else a.llm == "on")
        sys.exit(0 if all(v in ("ok", "cached", "provided") for v in res.values()) else 1)
    p = Project.load(a.project)
    out = Path(p.out)
    state = json.loads((out / "state.json").read_text()) if (out / "state.json").exists() else {}
    items = json.loads((out / "review.json").read_text()) if (out / "review.json").exists() else []
    if a.cmd == "status":
        for n in STAGES:
            st = state.get(n, {})
            print(f"{n:14s} {st.get('status', '-'):9s} {st.get('sec', ''):>7} {st.get('error', '')}")
        open_ = [i for i in items if not i.get("decision")]
        print(f"review: {len(open_)} open ({sum(1 for i in open_ if i['blocking'])} blocking) of {len(items)}")
    else:
        for i in items:
            mark = i.get("decision") or ("BLOCKING" if i["blocking"] else "open")
            print(f"[{mark}] {i['id']} ({i['stage']}, {i['source']}): {i['question']}\n    proposed: {json.dumps(i['proposed'], ensure_ascii=False)[:300]}")


if __name__ == "__main__":
    main()
