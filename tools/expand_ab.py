"""Inside the container (tools/run_in_isaac.sh): expand every plan of a dump with 8 procs and write verdict, error,
steps digest and seconds - run once per code version and compare the files for a bit-identical planner change."""
import contextlib, hashlib, io, json, multiprocessing as mp, sys, time
sys.path.insert(0, ".")

def one(item):
    from bmkgen import primitives as PR
    import numpy as np
    k, plan = item; t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            steps = PR.expand(plan, log=lambda m: None)
        txt = json.dumps(steps, sort_keys=True, default=lambda o: np.round(np.asarray(o, float), 6).tolist())
        return k, {"ok": True, "err": "", "n": len(steps), "dig": hashlib.sha1(txt.encode()).hexdigest()[:12], "sec": round(time.time() - t0, 2)}
    except Exception as e:
        return k, {"ok": False, "err": str(e)[:300], "sec": round(time.time() - t0, 2)}

if __name__ == "__main__":
    plans = json.load(open(sys.argv[1]))
    t0 = time.time()
    with mp.get_context("fork").Pool(8) as pool:
        res = dict(pool.imap_unordered(one, plans.items()))
    json.dump({"wall": round(time.time() - t0, 1), "res": res}, open(sys.argv[2], "w"), indent=1)
    print("wall", round(time.time() - t0, 1), "cpu", round(sum(v["sec"] for v in res.values()), 1))
