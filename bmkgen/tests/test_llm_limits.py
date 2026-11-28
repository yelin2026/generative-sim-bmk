"""LLM call limits (bmkgen/llm.py): cache hits return at once, a failed / timed-out Gemini call is retried then falls
back, at most max_concurrent calls run at a time. No network: _ask_gemini is replaced."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from bmkgen.llm import LLM


def _llm(tmp_path, **kw):
    m = LLM(tmp_path / "c", enabled=False, log=lambda *_: None, **kw)
    m.backend, m.fallback_models = "gemini", ["fb"]
    return m


def test_cache_hit_needs_no_slot(tmp_path):
    m = _llm(tmp_path, max_concurrent=1)
    m._ask_gemini = lambda *a, **k: {"x": 1}
    assert m.ask("s", "p", tag="t") == {"x": 1}
    m.slots.acquire()                     # every slot busy: a cached answer must still come back immediately
    t0 = time.time()
    assert m.ask("s", "p", tag="t") == {"x": 1}
    assert time.time() - t0 < 0.1
    m.slots.release()


def test_retry_then_fallback(tmp_path):
    m = _llm(tmp_path, attempts=2)
    seen = []

    def fake(model, *a, **k):
        seen.append(model)
        return {"ok": model} if model == "fb" else None      # primary times out / fails twice
    m._ask_gemini = fake
    assert m.ask("s", "p", tag="t") == {"ok": "fb"}
    assert seen == [m.model, m.model, "fb"] and m.stats["retries"] == 2


def test_max_concurrent(tmp_path):
    m = _llm(tmp_path, max_concurrent=3)
    live, peak, lock = [0], [0], threading.Lock()

    def fake(*a, **k):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return "a"
    m._ask_gemini = fake
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda i: m.ask("s", f"p{i}", tag="t"), range(12)))
    assert peak[0] == 3


def test_gemini_wall_clock_timeout(tmp_path):
    """a request that trickles past the limit is cut on the wall clock (the client timeout is per read)"""
    import pytest
    pytest.importorskip("google.genai")
    m = LLM(tmp_path / "c", enabled=False, log=lambda *_: None, call_timeout_s=0.2)

    class Slow:
        class models:
            @staticmethod
            def generate_content(**k):
                time.sleep(1.0)
    m.client = Slow()
    t0 = time.time()
    assert m._ask_gemini("x", "s", "p", None, None, False, 100, "t") is None
    assert time.time() - t0 < 0.6 and m.stats["timeouts"] == 1


def test_gemini_hedge(tmp_path):
    """the first request hangs, the hedged second one answers: the call returns the second answer early"""
    import pytest
    pytest.importorskip("google.genai")
    m = LLM(tmp_path / "c", enabled=False, log=lambda *_: None, call_timeout_s=2.0, hedge_s=0.1)
    n = [0]

    class R:
        text = "hello"

    class C:
        class models:
            @staticmethod
            def generate_content(**k):
                n[0] += 1
                if n[0] == 1:
                    time.sleep(1.5)
                return R()
    m.client = C()
    t0 = time.time()
    assert m._ask_gemini("x", "s", "p", None, None, False, 100, "t") == "hello"
    assert time.time() - t0 < 0.8 and m.stats["hedged"] == 1


def test_gemini_error_returns_fast(tmp_path):
    """a request that fails at once is reported at once (no hedging loop)"""
    import pytest
    pytest.importorskip("google.genai")
    m = LLM(tmp_path / "c", enabled=False, log=lambda *_: None, call_timeout_s=2.0, hedge_s=0.1)
    n = [0]

    class C:
        class models:
            @staticmethod
            def generate_content(**k):
                n[0] += 1
                raise ValueError("bad request")
    m.client = C()
    t0 = time.time()
    assert m._ask_gemini("x", "s", "p", None, None, False, 100, "t") is None
    assert time.time() - t0 < 0.3 and n[0] == 1 and m.stats["errors"] == 1


def test_thinking_by_tag(tmp_path):
    """s1 material votes ask Gemini with thinking "low" (tag prefix), the level is part of the cache key"""
    m = _llm(tmp_path)
    seen = []
    m._ask_gemini = lambda model, *a: seen.append(a[-1]) or {"x": 1}
    m.ask("s", "p", tag="s1_material_cola_v1")
    m.ask("s", "p", tag="s1_category_cola")
    assert seen == ["low", None]
    m.ask("s", "p", tag="s1_category_cola", thinking="high")      # other level: other cache entry
    assert seen == ["low", None, "high"]
