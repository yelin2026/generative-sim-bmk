"""Inside the container: expand each plan of a dump once, timed, with a cProfile of the slowest failing ones."""
import cProfile, contextlib, io, json, pstats, sys, time
sys.path.insert(0, ".")
from bmkgen import primitives as PR
plans = json.load(open(sys.argv[1])); keys = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else list(plans)
prof = cProfile.Profile(); rows = []
for k in keys:
    t0 = time.time(); ok, err = True, ""
    prof.enable()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            PR.expand(plans[k], log=lambda m: None)
    except Exception as e:
        ok, err = False, str(e)[:140]
    prof.disable()
    rows.append((round(time.time() - t0, 1), ok, k, err)); print(rows[-1], flush=True)
print("total", sum(r[0] for r in rows), "s; failing", sum(r[0] for r in rows if not r[1]), "s")
s = io.StringIO(); pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(45); print(s.getvalue()[:9000])
s = io.StringIO(); pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(20); print(s.getvalue()[:5000])
