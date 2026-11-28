"""shared GPU helpers (kept out of the stage modules so a stage that only waits for GPU memory does not
depend on, and get its cache invalidated by, the oracle code)"""
from __future__ import annotations

import os
import subprocess
import time

GPU_FREE_MB = 20000   # default wait threshold (same as s8_oracle.GPU_FREE_MB)


def gpu_wait(ctx, need_mb: int = GPU_FREE_MB, max_wait_s: float = 4 * 3600):
    """the workstation GPU is shared: wait until enough memory is free"""
    t0 = time.time()
    while True:
        try:
            sel = ["-i", os.environ["BMKGEN_GPU"]] if os.environ.get("BMKGEN_GPU", "").isdigit() else []   # devbox slot
            free = int(subprocess.run(["nvidia-smi", *sel, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=30).stdout.split()[0])
        except Exception:
            return None
        if free >= need_mb:
            return free
        if time.time() - t0 > max_wait_s:
            raise RuntimeError(f"GPU busy: {free} MB free after {max_wait_s:.0f} s (need {need_mb})")
        ctx.log(f"[gpu] {free} MB free < {need_mb}, waiting")
        time.sleep(120)
