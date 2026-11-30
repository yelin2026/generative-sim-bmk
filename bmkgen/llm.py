"""Language-model access for the stages that code cannot fully cover.

Design rule: the LLM only *proposes*; a code check accepts it or the item goes to the review queue.
Every call is cached on disk by a hash of (model, prompt, schema, images) so reruns are free and reproducible; a cache
hit returns before any limit or network work.
Limits (project llm: max_concurrent, call_timeout_s, attempts): at most GEMINI_MAX_CONCURRENT model calls at a time
(one semaphore per LLM, shared by the stage's thread pools); a Gemini call is cut after GEMINI_CALL_TIMEOUT_S, a timed
out / failed call is tried again GEMINI_ATTEMPTS - 1 times (every GEMINI_HEDGE_S without an answer one more
request (same prompt, another sampling seed) is sent in parallel, the first answer wins), then the fallback models get one try each; 429 / 5xx are
retried inside the client with a short backoff. Before (acceptance 2026-11-28 15:37): the google-genai client has no
timeout by default and one material vote waited 4 min 19 s (s1 276.8 s instead of ~70 s).

Which backend and model (settings()): environment BMKGEN_LLM_BACKEND / BMKGEN_LLM_MODEL / BMKGEN_LLM_FALLBACK
(comma list) > project `llm:` > site `llm:` > DEFAULT_MODELS[backend]. A model is only inherited from a level that
names the same backend, so `llm: {backend: openai, model: gpt-x}` in a project never runs gpt-x on Gemini.

Backends (`llm.backend`):
  gemini      - Google Gemini through google-genai. Vertex AI with the application default credentials (site
                llm.gcp.credentials, default ~/.config/gcloud/application_default_credentials.json; project = site /
                project llm.gcp.project, else the ADC file's quota_project_id), or, with no ADC file or
                llm.gcp.use_api_key, the Gemini API with the key in $GEMINI_API_KEY / $GOOGLE_API_KEY (llm.gcp.api_key_env).
                Default model gemini-4-argon, fallback gemini-4-hydrogen. Structured output via
                response_json_schema; web lookups via the Google Search tool. This is what experiments use
                on the workstation / 8-GPU host (user decision 2026-11-26: Claude Code tokens are too expensive there).
  claude_code - the Claude Code CLI on this machine (`claude -p`), headless. Structured output through
                --json-schema; images are passed as file paths the CLI may Read; web lookups use its own
                WebSearch / WebFetch tools. This is the default (user decision 2026-11-26).
  api         - the Anthropic Python SDK (needs ANTHROPIC_API_KEY or an `ant auth` profile).
  openai      - any OpenAI-compatible Chat Completions endpoint (OpenAI, DeepSeek, Qwen / DashScope, Kimi, Zhipu,
                OpenRouter, a local vLLM / Ollama / LM Studio server, ...): llm.openai.base_url (default $OPENAI_BASE_URL,
                else https://api.openai.com/v1), key from $<llm.openai.api_key_env> (default OPENAI_API_KEY; a local
                server may need none), llm.model required. Images as base64 data URLs (the model must accept images
                for s1 / s1b / s2). Structured output: llm.openai.json_mode json_schema (default; on a 400 the call is
                repeated with json_object) | json_object | prompt (schema in the prompt only). llm.openai.extra is
                merged into every request body (e.g. {temperature: 0} or provider options). No web lookup: s3's robot
                spec question is asked without it.
  off         - no model: ask() returns None, callers fall back to code defaults + a review item.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, List, Optional

MODEL = "claude-opus-5-5"
DEFAULT_MODELS = {                 # backend -> (model, fallback models) when no level names a model for that backend
    "gemini": ("gemini-4-argon", ["gemini-4-hydrogen"]),
    "claude_code": (MODEL, []),
    "api": (MODEL, []),
    "openai": ("", []),            # no sensible default: llm.model must be set
    "off": ("", []),
}
BACKENDS = tuple(DEFAULT_MODELS)
CLAUDE_BIN_CANDIDATES = ["claude", os.path.expanduser("~/.local/bin/claude")]
GEMINI_MAX_CONCURRENT = 12     # Vertex quota is far above this; 21 parallel s1 votes ran fine (2026-11-28)
GEMINI_CALL_TIMEOUT_S = 60.0   # wall clock per call; s1 calls took 2-54 s on 2026-11-28 (cold run 16:00), one hung 259 s


def _spawn(fn) -> Future:
    """run fn in a daemon thread (an abandoned request must not hold the process at exit, as pool threads do)"""
    f = Future()

    def run():
        try:
            f.set_result(fn())
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            f.set_exception(e)
    threading.Thread(target=run, daemon=True, name="bmkgen_llm").start()
    return f


GEMINI_HEDGE_S = 15.0          # every hedge_s without an answer: one more request (same prompt, another seed), the
                               # first answer wins. Measured 2026-11-28: 24 parallel text calls 2-11 s, 8 parallel 4-6 s,
                               # but single requests stall at random (> 200 s at 6 parallel), independent of load
# Gemini thinking level per cache-tag prefix (project llm.thinking overrides / extends): the s1 material votes, 6 assets
# x 3 votes with the Kosmo renders, took 41 s at the default level (tail 25 / 41 s) and 12 s at "low", all 18 answers
# identical (2026-11-28, gemini-4-argon). Kept here (llm.py is not a stage input) so no stage cache is invalidated.
THINKING_BY_TAG = {"s1_material_": "low"}
GEMINI_ATTEMPTS = 2            # tries on the primary model (timeout / network / API error), then each fallback once


def settings(project_llm: Optional[dict] = None, env: Optional[dict] = None) -> dict:
    """the llm settings a run uses: env > project llm > site llm > DEFAULT_MODELS (see the module docstring).
    Returns a dict with backend, model, fallback_models and every other key of the site / project llm sections
    (project keys over site keys; gcp / openai sub-dicts merged key by key)."""
    from . import sitecfg
    env = os.environ if env is None else env
    site = dict(sitecfg.get("llm") or {})
    proj = dict(project_llm or {})
    out = {k: v for k, v in site.items() if k not in ("model", "fallback_models")}
    for k, v in proj.items():
        if k in ("model", "fallback_models"):
            continue
        out[k] = {**(out.get(k) or {}), **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    backend = env.get("BMKGEN_LLM_BACKEND") or proj.get("backend") or site.get("backend") or "gemini"
    if backend not in BACKENDS:
        raise ValueError(f"llm backend {backend!r}: one of {', '.join(BACKENDS)}")
    model, fallback = DEFAULT_MODELS[backend]
    for lvl in (site, proj):                                    # a level's model counts only for its own backend
        if (lvl.get("backend") or site.get("backend") or "gemini") == backend:
            if lvl.get("model"):
                model, fallback = lvl["model"], list(lvl.get("fallback_models") or [])
            elif "fallback_models" in lvl:
                fallback = list(lvl.get("fallback_models") or [])
    if env.get("BMKGEN_LLM_MODEL"):
        model, fallback = env["BMKGEN_LLM_MODEL"], []
    if env.get("BMKGEN_LLM_FALLBACK") is not None and env.get("BMKGEN_LLM_FALLBACK") != "":
        fallback = [m.strip() for m in env["BMKGEN_LLM_FALLBACK"].split(",") if m.strip()]
    out.update(backend=backend, model=model, fallback_models=fallback)
    return out


class LLM:
    def __init__(self, cache_dir: Path, enabled: bool = True, model: str = MODEL, effort: str = "high",
                 backend: str = "claude_code", timeout_s: int = 900, oauth_token_file: str = "",
                 fallback_models: Optional[List[str]] = None, gcp: Optional[dict] = None, log=print,
                 max_concurrent: int = GEMINI_MAX_CONCURRENT, call_timeout_s: float = GEMINI_CALL_TIMEOUT_S,
                 attempts: int = GEMINI_ATTEMPTS, hedge_s: float = GEMINI_HEDGE_S, thinking: Optional[dict] = None,
                 openai: Optional[dict] = None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model, self.effort, self.timeout_s, self.log = model, effort, timeout_s, log
        self.backend = backend if enabled else "off"
        self.calls = 0
        self.slots = threading.BoundedSemaphore(max(1, int(max_concurrent)))
        self.thinking_by_tag = {**THINKING_BY_TAG, **(thinking or {})}
        self.call_timeout_s, self.attempts, self.hedge_s = float(call_timeout_s), max(1, int(attempts)), float(hedge_s)
        self.stats = {"timeouts": 0, "errors": 0, "retries": 0, "hedged": 0, "slowest_s": 0.0}
        self.claude = None
        self.client = None
        self.fallback_models = list(fallback_models or [])
        if self.backend == "openai" and not model:
            self.log("[llm] backend openai needs llm.model (or BMKGEN_LLM_MODEL); LLM off")
            self.backend = "off"
        self.env = dict(os.environ)
        self.env["PATH"] = os.path.expanduser("~/.local/bin") + os.pathsep + self.env.get("PATH", "")
        if oauth_token_file:   # a Claude Code login token file (CLAUDE_CODE_OAUTH_TOKEN), when the CLI itself is not logged in
            tf = Path(oauth_token_file).expanduser()
            if tf.exists():
                self.env["CLAUDE_CODE_OAUTH_TOKEN"] = tf.read_text().strip()
            else:
                self.log(f"[llm] token file {tf} not found; using the CLI's own login")
        if self.backend == "claude_code":
            self.claude = next((b for b in CLAUDE_BIN_CANDIDATES if shutil.which(b)), None)
            if not self.claude:
                self.log("[llm] claude CLI not found; LLM steps fall back to code defaults + review queue")
                self.backend = "off"
        elif self.backend == "gemini":
            try:
                from google import genai
                from . import sitecfg
                g = {**(sitecfg.get("llm.gcp") or {}), **{k: v for k, v in (gcp or {}).items() if v is not None}}   # project llm.gcp over the site
                adc = Path(g.get("credentials") or "~/.config/gcloud/application_default_credentials.json").expanduser()
                key_env = [g["api_key_env"]] if g.get("api_key_env") else ["GEMINI_API_KEY", "GOOGLE_API_KEY"]
                key = next((os.environ[k] for k in key_env if os.environ.get(k)), "")
                from google.genai import types
                # the client timeout is per read (a slow trickle can exceed it): the wall-clock limit is in _ask_gemini
                ho = types.HttpOptions(timeout=int(2 * self.call_timeout_s * 1000),
                                       retry_options=types.HttpRetryOptions(attempts=3, initial_delay=1.0, max_delay=8.0))
                if key and (g.get("use_api_key") or not adc.exists()):     # Gemini API (AI Studio key), no GCP project
                    self.client = genai.Client(api_key=key, http_options=ho)
                    self.log("[llm] Gemini API with an API key")
                else:
                    if not adc.exists():
                        raise FileNotFoundError(f"no ADC file {adc} and no ${' / $'.join(key_env)}")
                    project = g.get("project") or json.loads(adc.read_text()).get("quota_project_id")
                    os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", str(adc))
                    self.client = genai.Client(vertexai=True, project=project, location=g.get("location", "global"),
                                               http_options=ho)
            except Exception as e:
                self.log(f"[llm] Gemini unavailable ({type(e).__name__}: {e}); LLM off")
                self.backend = "off"
        elif self.backend == "api":
            try:
                import anthropic
                self.client = anthropic.Anthropic()
            except Exception as e:
                self.log(f"[llm] Anthropic SDK unavailable ({type(e).__name__}: {e}); LLM off")
                self.backend = "off"
        elif self.backend == "openai":
            o = dict(openai or {})
            self.oa_base = (o.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            self.oa_key = os.environ.get(o.get("api_key_env") or "OPENAI_API_KEY", "")
            self.oa_mode = o.get("json_mode", "json_schema")
            self.oa_extra = dict(o.get("extra") or {})
            self.oa_tokens_field = o.get("max_tokens_field", "max_tokens")
            self.oa_web_warned = False
            if not self.oa_key and "api.openai.com" in self.oa_base:
                self.log(f"[llm] no ${o.get('api_key_env') or 'OPENAI_API_KEY'} for {self.oa_base}; LLM off")
                self.backend = "off"

    @property
    def enabled(self) -> bool:
        return self.backend != "off"

    # ------------------------------------------------------------------ core
    def ask(self, system: str, prompt: str, schema: Optional[dict] = None, images: Optional[List[Path]] = None,
            web: bool = False, max_tokens: int = 16000, tag: str = "", thinking: Optional[str] = None) -> Optional[Any]:
        """returns parsed JSON (when schema is given) or text; None when unavailable / refused / invalid.
        thinking: Gemini thinking level for this call ("minimal" / "low" / "medium" / "high"; None = model default),
        part of the cache key when set"""
        thinking = thinking or next((v for k, v in self.thinking_by_tag.items() if (tag or "").startswith(k)), None)
        kd = {"m": self.model, "s": system, "p": prompt, "schema": schema, "web": web,
              "img": [_file_hash(p) for p in (images or [])]}
        if thinking:
            kd["thinking"] = thinking
        key_src = json.dumps(kd, sort_keys=True)
        key = hashlib.sha256(key_src.encode()).hexdigest()[:24]
        cpath = self.cache_dir / f"{tag or 'q'}_{key}.json"
        if cpath.exists():
            return json.loads(cpath.read_text())["answer"]
        if not self.enabled:
            return None
        with self.slots:
            t0 = time.time()
            if self.backend == "claude_code":
                answer = self._ask_cli(system, prompt, schema, images, web, tag)
            elif self.backend in ("gemini", "openai"):
                answer = None
                tries = [self.model] * self.attempts + list(self.fallback_models)
                for i, m in enumerate(tries):
                    if i:
                        self.stats["retries"] += 1
                    if self.backend == "gemini":
                        answer = self._ask_gemini(m, system, prompt, schema, images, web, max_tokens, tag, thinking)
                    else:
                        answer = self._ask_openai(m, system, prompt, schema, images, web, max_tokens, tag)
                    if answer is not None:
                        break
            else:
                answer = self._ask_api(system, prompt, schema, images, web, max_tokens, tag)
            self.stats["slowest_s"] = round(max(self.stats["slowest_s"], time.time() - t0), 1)
        if answer is None:
            return None
        if schema is not None and not _schema_ok(answer, schema):
            self.log(f"[llm] answer does not match the schema ({tag}); ignored")
            return None
        self.calls += 1
        cpath.write_text(json.dumps({"tag": tag, "model": self.model, "backend": self.backend, "answer": answer},
                                    ensure_ascii=False, indent=1))
        return answer

    def _ask_cli(self, system, prompt, schema, images, web, tag):
        tools = ["Read"] + (["WebSearch", "WebFetch"] if web else [])
        text = prompt
        if images:
            text += "\n\nImages to look at (open each with the Read tool):\n" + "\n".join(str(Path(p).resolve()) for p in images)
        cmd = [self.claude, "-p", text, "--output-format", "json", "--model", self.model,
               "--append-system-prompt", system, "--allowedTools", ",".join(tools)]
        if images:
            for d in sorted({str(Path(p).resolve().parent) for p in images}):
                cmd += ["--add-dir", d]
        if schema is not None:
            cmd += ["--json-schema", json.dumps(schema)]
        with tempfile.TemporaryDirectory(prefix="bmkgen_llm_") as cwd:
            try:
                r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=self.timeout_s, env=self.env)
            except subprocess.TimeoutExpired:
                self.log(f"[llm] claude CLI timed out ({tag})")
                return None
        if r.returncode != 0:
            self.log(f"[llm] claude CLI exit {r.returncode} ({tag}): {r.stderr.strip()[-300:]}")
            return None
        try:
            out = json.loads(r.stdout)
        except json.JSONDecodeError:
            self.log(f"[llm] claude CLI printed non-JSON ({tag})")
            return None
        if out.get("is_error"):
            self.log(f"[llm] claude CLI error ({tag}): {str(out.get('result'))[:300]}")
            return None
        if schema is None:
            return (out.get("result") or "").strip()
        if isinstance(out.get("structured_output"), (dict, list)):
            return out["structured_output"]
        return _first_json(out.get("result") or "")

    def _ask_gemini(self, model, system, prompt, schema, images, web, max_tokens, tag, thinking=None):
        from google.genai import errors, types
        parts = [types.Part.from_bytes(data=Path(p).read_bytes(), mime_type=_mime(p)) for p in images or []]
        parts.append(types.Part.from_text(text=prompt))
        cfg = {"system_instruction": system, "max_output_tokens": max_tokens}
        if thinking:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=thinking.upper())
        if web:   # search grounding cannot be combined with a response schema: ask for JSON in the prompt instead
            cfg["tools"] = [types.Tool(google_search=types.GoogleSearch())]
            if schema is not None:
                parts[-1] = types.Part.from_text(text=prompt + "\n\nAnswer with one JSON value matching this JSON schema, nothing else:\n"
                                                 + json.dumps(schema))
        elif schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = schema
        def call(k=0):    # hedge k > 0: another sampling seed, so the request is not routed like the stuck one
            c = dict(cfg, seed=k) if k else cfg
            return self.client.models.generate_content(model=model, contents=[types.Content(role="user", parts=parts)],
                                                       config=types.GenerateContentConfig(**c))
        pending, t_end, err = {_spawn(call)}, time.time() + self.call_timeout_s, None
        try:
            r = None
            while r is None:  # every hedge_s without an answer one more identical request; the first answer wins
                left = t_end - time.time()
                if left <= 0:
                    raise FutureTimeout()
                done, pending = wait(pending, timeout=min(self.hedge_s, left), return_when=FIRST_COMPLETED)
                for f in done:
                    if f.exception() is None:
                        r = f.result()
                        break
                    err = err or f.exception()
                if r is not None:
                    break
                if not pending and err is not None:
                    raise err                         # every request so far failed: the caller retries / falls back
                if not done and self.hedge_s < self.call_timeout_s and t_end - time.time() > 0:
                    self.stats["hedged"] += 1
                    k = self.stats["hedged"]
                    pending.add(_spawn(lambda: call(k)))
        except FutureTimeout:
            self.stats["timeouts"] += 1
            self.log(f"[llm] Gemini {model} no answer within {self.call_timeout_s:g} s ({tag}); retrying")
            return None
        except errors.APIError as e:
            self.stats["errors"] += 1
            self.log(f"[llm] Gemini {model} error {getattr(e, 'code', '')} ({tag}): {str(e)[:200]}")
            return None
        except Exception as e:   # network / auth / timeout (httpx.TimeoutException after call_timeout_s)
            if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
                self.stats["timeouts"] += 1
                self.log(f"[llm] Gemini {model} timed out after {self.call_timeout_s:g} s ({tag})")
            else:
                self.stats["errors"] += 1
                self.log(f"[llm] Gemini {model} failed ({tag}): {type(e).__name__}: {str(e)[:200]}")
            return None
        text = (r.text or "").strip()
        if not text:
            self.log(f"[llm] Gemini {model} returned no text ({tag})")
            return None
        return _first_json(text) if schema is not None else text

    def _ask_openai(self, model, system, prompt, schema, images, web, max_tokens, tag):
        import base64
        import urllib.error
        import urllib.request
        if web and not self.oa_web_warned:
            self.log("[llm] backend openai has no web lookup; asking without it")
            self.oa_web_warned = True
        user = prompt
        if images:
            user = [{"type": "text", "text": prompt}] + [
                {"type": "image_url", "image_url": {"url": f"data:{_mime(p)};base64,"
                                                          + base64.standard_b64encode(Path(p).read_bytes()).decode()}}
                for p in images]
        for _ in range(3):                    # at most: json_schema -> json_object fallback, max_tokens field switch
            sys_text, body = system, {"model": model}
            if schema is not None:
                if self.oa_mode == "json_schema":
                    body["response_format"] = {"type": "json_schema",
                                               "json_schema": {"name": "answer", "schema": schema}}
                else:
                    sys_text += ("\n\nAnswer with one JSON value matching this JSON schema, nothing else:\n"
                                 + json.dumps(schema))
                    if self.oa_mode == "json_object":
                        body["response_format"] = {"type": "json_object"}
            body["messages"] = [{"role": "system", "content": sys_text}, {"role": "user", "content": user}]
            body[self.oa_tokens_field] = max_tokens
            body.update(self.oa_extra)
            req = urllib.request.Request(self.oa_base + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  **({"Authorization": f"Bearer {self.oa_key}"} if self.oa_key else {})})
            try:
                with urllib.request.urlopen(req, timeout=self.call_timeout_s) as r:
                    out = json.loads(r.read().decode())
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:400]
                if e.code == 400 and "max_completion_tokens" in msg and self.oa_tokens_field != "max_completion_tokens":
                    self.oa_tokens_field = "max_completion_tokens"           # newer OpenAI reasoning models
                    continue
                if e.code == 400 and schema is not None and self.oa_mode == "json_schema":
                    self.log(f"[llm] {model}: json_schema rejected ({msg[:120]}); using json_object from now on")
                    self.oa_mode = "json_object"
                    continue
                self.stats["errors"] += 1
                self.log(f"[llm] {model} HTTP {e.code} ({tag}): {msg[:200]}")
                return None
            except Exception as e:      # timeout / connection / bad JSON
                if "timed out" in str(e).lower() or "timeout" in type(e).__name__.lower():
                    self.stats["timeouts"] += 1
                    self.log(f"[llm] {model} no answer within {self.call_timeout_s:g} s ({tag})")
                else:
                    self.stats["errors"] += 1
                    self.log(f"[llm] {model} failed ({tag}): {type(e).__name__}: {str(e)[:200]}")
                return None
        else:
            return None
        try:
            c = out["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            self.log(f"[llm] {model} unexpected response ({tag}): {str(out)[:200]}")
            return None
        if isinstance(c, list):
            c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
        text = c.strip()
        if not text:
            self.log(f"[llm] {model} returned no text ({tag})")
            return None
        return _first_json(text) if schema is not None else text

    def _ask_api(self, system, prompt, schema, images, web, max_tokens, tag):
        import base64
        import anthropic
        content = [{"type": "image", "source": {"type": "base64", "media_type": _mime(p),
                                                "data": base64.standard_b64encode(Path(p).read_bytes()).decode()}}
                   for p in images or []]
        content.append({"type": "text", "text": prompt})
        kw = dict(model=self.model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": content}],
                  thinking={"type": "adaptive"}, output_config={"effort": self.effort})
        if schema is not None:
            kw["output_config"]["format"] = {"type": "json_schema", "schema": schema}
        if web:
            kw["tools"] = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 8},
                           {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 8}]
        try:
            with self.client.messages.stream(**kw) as stream:
                msg = stream.get_final_message()
        except anthropic.RateLimitError as e:
            self.log(f"[llm] rate limited ({tag}): {e}")
            return None
        except anthropic.APIStatusError as e:
            self.log(f"[llm] API error {e.status_code} ({tag}): {e.message}")
            return None
        except anthropic.APIConnectionError as e:
            self.log(f"[llm] connection error ({tag}): {e}")
            return None
        if msg.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        return _first_json(text) if schema is not None else text


def _first_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("\n") + 1:] if "\n" in text else text
    for start in range(len(text)):
        if text[start] in "{[":
            try:
                return json.JSONDecoder().raw_decode(text[start:])[0]
            except json.JSONDecodeError:
                continue
    return None


def _schema_ok(v, schema) -> bool:
    """minimal check: type + required keys of the top level (full validation is the caller's code check)"""
    t = schema.get("type")
    if t == "object":
        return isinstance(v, dict) and all(k in v for k in schema.get("required", []))
    if t == "array":
        return isinstance(v, list)
    return True


def _file_hash(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def _mime(p) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
        Path(p).suffix.lower(), "image/png")
