"""s9 flail null policy capped at --flail-s (rules.FLAIL_S): the real oracle_server process driven over its websocket"""
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

msgpack = pytest.importorskip("msgpack")
ws_client = pytest.importorskip("websockets.sync.client")
SERVER = Path(__file__).resolve().parents[1] / "oracle_server.py"


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _drive(tmp_path, flail_s, calls):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"task_id": "T", "layout": "L0"}))
    idle = tmp_path / "idle"
    port = _port()
    cmd = [sys.executable, str(SERVER), "--plan", str(plan), "--policy", "flail", "--port", str(port),
           "--idle-file", str(idle), "--idle-chunk", "30"] + (["--flail-s", str(flail_s)] if flail_s else [])
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                c = ws_client.connect(f"ws://127.0.0.1:{port}", max_size=None)
                break
            except OSError:
                time.sleep(0.1)
        out = []
        q = [0.1 * i for i in range(14)]
        for k in range(calls):
            c.send(msgpack.packb({"params": {"episode_idx": 0, "states": {"arm_joint_states": q}}}))
            out.append(msgpack.unpackb(c.recv(), raw=False)["result"])
        c.close()
        return out, idle
    finally:
        p.terminate()
        p.wait(10)


def test_flail_sweeps_then_holds_and_idles(tmp_path):
    out, idle = _drive(tmp_path, 4.0, 8)                       # 30 steps / call = 1 s: 4 calls of sweeping
    for arm in ("left_arm", "right_arm"):
        rows = [r[arm]["values"] for r in out]
        assert len(set(json.dumps(x) for x in rows[0])) > 1    # sweeping: the posture changes within a chunk
        assert all(len(set(json.dumps(x) for x in r)) == 1 for r in rows[4:])          # then one posture
        assert len(set(json.dumps(r) for r in rows[4:])) == 1
    last_sweep = out[3]["left_arm"]["values"][-1]
    hold = out[4]["left_arm"]["values"][0]
    assert max(abs(a - b) for a, b in zip(last_sweep, hold)) < 0.1   # no jump at the end of the sweep
    assert json.loads(idle.read_text())["why"] == "flail_done"


def test_flail_uncapped_never_idles(tmp_path):
    out, idle = _drive(tmp_path, 0, 6)
    assert not idle.exists()
    assert len(set(json.dumps(r["left_arm"]["values"]) for r in out)) == 6


def test_s8_passes_flail_s():
    s8 = (Path(__file__).resolve().parents[1] / "stages" / "s8_oracle.py").read_text()
    assert 'policy == "flail" and early' in s8 and '"--flail-s"' in s8
    from bmkgen import rules
    assert rules.FLAIL_S > 0
