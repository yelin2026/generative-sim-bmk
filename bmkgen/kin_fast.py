"""Fused batched IK for kin.Chain.solve_batch (modes pose / pos / axis without constraints - every s5 plan_check
call: reach_check.HostPlanner -> kin.PoseTracker). bmkgen/ik_kernel.cu runs the whole damped-least-squares loop of
one row per CUDA thread (cuRobo-style: many seeds / targets in one launch, no per-iteration kernel launches) or per
loop iteration of a plain C++ build; float64, the same algorithm as the numpy code (tests/test_kin_fast.py compares
them on random targets). The numpy version spends ~0.45 ms of interpreter overhead per iteration however few rows
it has, and s5 calls it with 1-16 rows most of the time.

Switch: env BMKGEN_IK (inherited by the s5 workers) or set_backend():
    numpy (default; s5 uses layout.ik_backend = cpu) | cpu (C++ build) | cuda (GPU, all calls) | auto (GPU for >= AUTO_GPU_ROWS rows, C++ below)
Fallbacks: no nvcc / no GPU / CUDA init failed -> cpu; no compiler -> numpy (solve() returns None). The libraries are
built on first use into ~/.cache/bmkgen/ik/<host>-<source hash>/ (g++ ~2 s, nvcc ~20 s; file lock, so forked workers
wait for one build). CUDA contexts cannot cross fork(): a process initialises its own context on its first GPU call;
a child forked after its parent touched CUDA uses the C++ build instead.
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import time
import sys
from pathlib import Path
from typing import Optional

import numpy as np

SRC = Path(__file__).with_name("ik_kernel.cu")
CACHE = Path(os.environ.get("BMKGEN_IK_CACHE", str(Path.home() / ".cache" / "bmkgen" / "ik")))
BACKENDS = ("numpy", "cpu", "cuda", "auto")
AUTO_GPU_ROWS = 4096      # auto: rows per call from which the GPU beats the C++ loop. 12-12 (tools/bench_ik_kernel.py,
                          # RTX PRO 6000, G2 right arm, converging targets): C++ 147k rows/s flat, CUDA ~29 ms fixed
                          # per call + 1.2M rows/s at 100k rows, so they cross at ~4.3k rows (28k rows/s at 480,
                          # 65k at 1920). s5 never gets there: its biggest call is one grasp block's candidates x
                          # seeds (480 rows with the planner's random seeds, ~190 with layout.ik_seed_lib), and the
                          # draws run in parallel worker processes, whose C++ IK together (16 x 147k rows/s) beats
                          # the one GPU even at 100k-row batches - batching s5's IK across draws onto the GPU would
                          # be slower, not faster
NMAX = 16                 # chain joints the kernel holds (ik_kernel.cu NMAX)
MODES = {"pose": 0, "pos": 1, "axis": 2}

_backend = os.environ.get("BMKGEN_IK", "numpy").strip().lower() or "numpy"
_libs = {}                # kind -> ctypes lib | None (build / load failed)
_cuda = {"pid": None, "ok": None, "tainted": False}
_warned = set()


def set_backend(name: str):
    global _backend
    name = (name or "numpy").lower()
    if name not in BACKENDS:
        raise ValueError(f"BMKGEN_IK must be one of {BACKENDS}, got {name}")
    _backend = name


def backend() -> str:
    return _backend


def _warn(msg: str):
    if msg not in _warned:
        _warned.add(msg)
        print(f"[kin_fast] {msg}", file=sys.stderr, flush=True)


def _after_fork_child():
    # a context made by the parent is unusable in the child; one made by nobody is fine to create here
    if _cuda["pid"] is not None and _cuda["ok"]:
        _cuda["tainted"] = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _build(kind: str) -> Optional[Path]:
    src = SRC.read_bytes()
    tag = hashlib.sha256(src).hexdigest()[:12]
    d = CACHE / f"{socket.gethostname()}-{tag}"
    out = d / f"libik{kind}.so"
    if out.exists():
        return out
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f".{kind}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if out.exists():
            return out
        tmp = d / f".libik{kind}.{os.getpid()}.so"
        if kind == "cpu":
            cxx = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("c++")
            if not cxx:
                raise RuntimeError("no C++ compiler")
            cmd = [cxx, "-O3", "-shared", "-fPIC", "-x", "c++", str(SRC), "-o", str(tmp)]
        else:
            nvcc = shutil.which("nvcc") or next((p for p in ("/usr/local/cuda/bin/nvcc",) if os.path.exists(p)), None)
            if not nvcc:
                raise RuntimeError("no nvcc")
            # sm_80/sm_90 SASS + compute_90 PTX (the driver JITs it for newer GPUs: RTX 5090 / PRO 6000 = sm_120)
            cmd = [nvcc, "-O3", "-shared", "-Xcompiler", "-fPIC", "-x", "cu", "-gencode", "arch=compute_80,code=sm_80",
                   "-gencode", "arch=compute_90,code=[sm_90,compute_90]", str(SRC), "-o", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd[:1])} failed: {r.stderr[-600:]}")
        os.replace(tmp, out)
    return out


def _lib(kind: str):
    if kind not in _libs:
        try:
            lib = ctypes.CDLL(str(_build(kind)))
            lib.ik_solve.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.ik_solve.restype = ctypes.c_int
            lib.ik_init.argtypes = [ctypes.c_int]
            lib.ik_init.restype = ctypes.c_int
            _libs[kind] = lib
        except Exception as e:  # noqa: BLE001
            _warn(f"{kind} IK unavailable ({type(e).__name__}: {str(e)[:300]})")
            _libs[kind] = None
    return _libs[kind]


def _cuda_lib():
    """the CUDA library with a context of this process, or None"""
    if _cuda["tainted"]:
        _warn(f"pid {os.getpid()}: forked after the parent used CUDA - C++ IK in this process")
        return None
    lib = _lib("cuda")
    if lib is None:
        return None
    if _cuda["pid"] != os.getpid():
        dev = os.environ.get("BMKGEN_GPU", "")
        rc = lib.ik_init(int(dev) if dev.isdigit() else -1)
        _cuda.update(pid=os.getpid(), ok=rc == 0)
        if rc != 0:
            _warn(f"CUDA init failed (rc {rc}) - C++ IK")
    return lib if _cuda["ok"] else None


def warm(kind: Optional[str] = None):
    """build the libraries of the current backend now (before a worker pool forks); no CUDA context is created"""
    kind = kind or _backend
    if kind in ("cpu", "cuda", "auto"):
        _lib("cpu")
    if kind in ("cuda", "auto"):
        _lib("cuda")


# ----------------------------------------------------------------------------- call profile (BMKGEN_IK_PROF)
# env BMKGEN_IK_PROF=<file>: every solve() call is counted per (caller, rows) and the per-process histogram is
# appended as one json line at exit (the forked s5 workers each append their own). tools/ik_prof.py sums them.
_PROF = os.environ.get("BMKGEN_IK_PROF") or ""
_prof_calls = {}          # (caller, rows) -> [n_calls, seconds]
_prof_n = [0]


def _prof_add(rows: int, sec: float):
    try:
        parts = []
        for d in (3, 4, 5):
            f = sys._getframe(d)
            parts.append("%s.%s:%d" % (Path(f.f_code.co_filename).stem, f.f_code.co_name, f.f_lineno))
        caller = " <- ".join(parts)
    except Exception:  # noqa: BLE001
        caller = "?"
    e = _prof_calls.setdefault((caller, int(rows)), [0, 0.0])
    e[0] += 1
    e[1] += sec
    _prof_n[0] += 1
    if _prof_n[0] >= int(os.environ.get("BMKGEN_IK_PROF_FLUSH") or 50):        # flush: a pool worker killed with SIGKILL would lose the rest
        _prof_dump()
        _prof_calls.clear()
        _prof_n[0] = 0


def _prof_dump():
    if not _prof_calls:
        return
    rec = {"pid": os.getpid(), "backend": _backend,
           "calls": [{"caller": c, "rows": r, "n": n, "sec": round(t, 4)} for (c, r), (n, t) in _prof_calls.items()]}
    with open(_PROF, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(rec) + "\n")


def _prof_sig(sig, frm):          # pool workers are stopped with SIGTERM, which skips atexit
    _prof_dump()
    _prof_calls.clear()
    os._exit(0)


if _PROF:
    import atexit
    import signal
    atexit.register(_prof_dump)
    try:
        signal.signal(signal.SIGTERM, _prof_sig)
    except Exception:  # noqa: BLE001
        pass


def consts(chain, mode, active, lo, hi, q_rest, P) -> np.ndarray:
    n = chain.n
    hdr = [n, MODES[mode], P.iters, P.w_rot, P.damping, P.max_step, P.null_gain, P.done_pos,
           np.radians(P.done_rot_deg), P.stall_iters, P.null_until]
    rev = np.array([k != "prismatic" for k in chain.kinds], float)
    return np.concatenate([np.asarray(hdr, float), chain.T_pre[:, :3, :].reshape(-1), chain.axes.reshape(-1), rev,
                           chain.T_post[:3, :].reshape(-1), np.asarray(active, float), lo, hi, q_rest])


def solve(chain, p_t, rot_t, Q0, active, lo, hi, mode, q_rest, P, kind: Optional[str] = None):
    """Chain.solve_batch without constraints on the fused kernel -> (Q, pos_err, rot_err, viol, iterations) or
    None when the backend is numpy / unsupported / unavailable"""
    kind = kind or _backend
    if kind == "numpy" or mode not in MODES or chain.n > NMAX or chain.n == 0:
        return None
    Q0 = np.atleast_2d(np.asarray(Q0, float))
    N = Q0.shape[0]
    if N == 0:
        return None
    lib = None
    if kind == "cuda" or (kind == "auto" and N >= AUTO_GPU_ROWS):
        lib = _cuda_lib()
    if lib is None:
        lib = _lib("cpu")
        if lib is None:
            return None
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    q_rest = np.clip(chain.q_default if q_rest is None else np.asarray(q_rest, float), lo, hi)
    C = consts(chain, mode, active, lo, hi, q_rest, P)
    if mode == "pose":
        R = np.asarray(rot_t, float).reshape(N, 9)
    elif mode == "axis":
        R = np.asarray(rot_t, float).reshape(N, 3)
    else:
        R = np.zeros((N, 0))
    buf = np.ascontiguousarray(np.concatenate([C, np.asarray(p_t, float).reshape(-1), R.reshape(-1), Q0.reshape(-1)]))
    out = np.empty(N * (chain.n + 3))
    _t0 = time.perf_counter() if _PROF else 0.0
    rc = lib.ik_solve(buf.ctypes.data, len(C), N, R.shape[1], out.ctypes.data)
    if _PROF:
        _prof_add(N, time.perf_counter() - _t0)
    if rc != 0:
        _warn(f"ik_solve rc {rc} - numpy IK for this call")
        return None
    n = chain.n
    Q = out[:N * n].reshape(N, n)
    pe, re, its = out[N * n:N * n + N], out[N * n + N:N * n + 2 * N], out[N * n + 2 * N:]
    return Q, pe, re, np.zeros(N), its
