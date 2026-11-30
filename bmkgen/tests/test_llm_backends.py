"""model choice (llm.settings: env > project > site > backend default) and the OpenAI-compatible backend (bmkgen/llm.py)"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from bmkgen import llm as L
from bmkgen import sitecfg


@pytest.fixture
def site(tmp_path, monkeypatch):
    def make(llm_section):
        f = tmp_path / "site.yaml"
        f.write_text(json.dumps({"llm": llm_section}))       # JSON is YAML
        monkeypatch.setenv("BMKGEN_SITE", str(f))
        sitecfg.reload()
    yield make
    monkeypatch.delenv("BMKGEN_SITE", raising=False)
    sitecfg.reload()


def test_settings_order(site):
    site({"backend": "gemini"})
    s = L.settings({}, env={})
    assert (s["backend"], s["model"], s["fallback_models"]) == ("gemini", "gemini-4-argon", ["gemini-4-hydrogen"])
    # project switches backend: the site's model is not carried over
    site({"backend": "gemini", "model": "gemini-4-x"})
    s = L.settings({"backend": "openai", "model": "qwen-max", "openai": {"base_url": "http://h/v1"}}, env={})
    assert (s["backend"], s["model"], s["fallback_models"], s["openai"]["base_url"]) == ("openai", "qwen-max", [], "http://h/v1")
    s = L.settings({"backend": "claude_code"}, env={})
    assert s["model"] == L.MODEL
    # site model applies when the project only sets other keys; project fallback list alone
    assert L.settings({"effort": "low"}, env={})["model"] == "gemini-4-x"
    # site names an openai server, project file says nothing: everything comes from the site
    site({"backend": "openai", "model": "deepseek-chat", "openai": {"base_url": "https://api.deepseek.com/v1",
                                                                     "api_key_env": "DEEPSEEK_API_KEY"}})
    s = L.settings(None, env={})
    assert (s["backend"], s["model"], s["openai"]["api_key_env"]) == ("openai", "deepseek-chat", "DEEPSEEK_API_KEY")
    # project sub-dict merged over the site's
    assert L.settings({"openai": {"json_mode": "prompt"}}, env={})["openai"] == {
        "base_url": "https://api.deepseek.com/v1", "api_key_env": "DEEPSEEK_API_KEY", "json_mode": "prompt"}
    # environment wins
    s = L.settings({"backend": "gemini"}, env={"BMKGEN_LLM_BACKEND": "openai", "BMKGEN_LLM_MODEL": "gpt-x",
                                                "BMKGEN_LLM_FALLBACK": "gpt-y, gpt-z"})
    assert (s["backend"], s["model"], s["fallback_models"]) == ("openai", "gpt-x", ["gpt-y", "gpt-z"])
    with pytest.raises(ValueError):
        L.settings({"backend": "nope"}, env={})


class _Srv:
    """a fake OpenAI-compatible /chat/completions; reply(body) -> (status, json)"""

    def __init__(self, reply):
        self.bodies, self.headers = [], []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(n))
                outer.bodies.append(body)
                outer.headers.append(dict(self.headers))
                code, out = reply(body)
                data = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"

    def close(self):
        self.httpd.shutdown()


def _ok(content):
    return 200, {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _llm(tmp_path, srv, **o):
    return L.LLM(tmp_path / "cache", backend="openai", model="m1", openai={"base_url": srv.url, **o}, log=lambda *_: None,
                 call_timeout_s=10)


SCHEMA = {"type": "object", "required": ["category"], "properties": {"category": {"type": "string"}}}


def test_openai_structured_images_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k-test")
    srv = _Srv(lambda b: _ok('{"category": "mug"}'))
    try:
        png = tmp_path / "r.png"
        png.write_bytes(b"\x89PNG fake")
        m = _llm(tmp_path, srv)
        assert m.enabled
        assert m.ask("sys", "what is it", schema=SCHEMA, images=[png], tag="s1_category_x") == {"category": "mug"}
        b, h = srv.bodies[0], srv.headers[0]
        assert b["model"] == "m1" and b["response_format"]["type"] == "json_schema"
        assert b["response_format"]["json_schema"]["schema"] == SCHEMA and b["max_tokens"] == 16000
        assert b["messages"][0] == {"role": "system", "content": "sys"}
        img = b["messages"][1]["content"][1]["image_url"]["url"]
        assert img.startswith("data:image/png;base64,") and h["Authorization"] == "Bearer k-test"
        assert m.ask("sys", "what is it", schema=SCHEMA, images=[png], tag="s1_category_x") == {"category": "mug"}
        assert len(srv.bodies) == 1                                   # cache hit, no second request
        assert m.ask("sys", "plain", tag="t") == '{"category": "mug"}'  # text answer without schema
    finally:
        srv.close()


def test_openai_fallbacks(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def reply(b):
        if b.get("response_format", {}).get("type") == "json_schema":
            return 400, {"error": {"message": "response_format json_schema is not supported"}}
        if "max_tokens" in b:
            return 400, {"error": {"message": "use max_completion_tokens instead"}}
        return _ok('```json\n{"category": "pen"}\n```')
    srv = _Srv(reply)
    try:
        m = _llm(tmp_path, srv, extra={"temperature": 0})
        assert m.ask("sys", "q", schema=SCHEMA, tag="a") == {"category": "pen"}
        last = srv.bodies[-1]
        assert last["response_format"] == {"type": "json_object"} and "max_completion_tokens" in last
        assert "JSON schema" in last["messages"][0]["content"] and last["temperature"] == 0
        assert "Authorization" not in srv.headers[-1]                 # local server without a key
        assert m.oa_mode == "json_object"                             # remembered for later calls
    finally:
        srv.close()


def test_openai_errors_retry_fallback_model(tmp_path):
    srv = _Srv(lambda b: (500, {"error": "down"}) if b["model"] == "m1" else _ok('{"category": "cup"}'))
    try:
        m = L.LLM(tmp_path / "c", backend="openai", model="m1", fallback_models=["m2"], attempts=2,
                  openai={"base_url": srv.url}, log=lambda *_: None)
        assert m.ask("s", "q", schema=SCHEMA, tag="b") == {"category": "cup"}
        assert [b["model"] for b in srv.bodies] == ["m1", "m1", "m2"] and m.stats["errors"] == 2
    finally:
        srv.close()


def test_openai_needs_model_and_key(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert not L.LLM(tmp_path / "a", backend="openai", model="", log=lambda *_: None).enabled
    assert not L.LLM(tmp_path / "b", backend="openai", model="gpt-x", log=lambda *_: None).enabled   # api.openai.com, no key
    assert L.LLM(tmp_path / "c", backend="openai", model="qwen", openai={"base_url": "http://localhost:8000/v1"},
                 log=lambda *_: None).enabled
